import json
import os
import uuid

from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from langchain_voyageai import VoyageAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.ingestion.embedder import MODEL_NAME, to_documents, with_retry

load_dotenv()

COLLECTION = "it_documents"
VECTOR_SIZE = 1024  # voyage-4 gives 1,024 numbers per vector


# Part 1: use Qdrant Cloud if a URL is in .env, otherwise a local folder
def get_client():
    url = os.getenv("QDRANT_URL")
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=60)
    return QdrantClient(path="data/qdrant")


# Part 2: create the collection once, if it does not exist yet
def create_collection(client):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


# Part 3: the same chunk id always gives the same Qdrant id, so a new run replaces it
def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


# Part 4: the vector store, used for saving and for searching
def get_store(client):
    embeddings = VoyageAIEmbeddings(model=MODEL_NAME, batch_size=20)
    return QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=embeddings)


# Part 5: send the chunks in small groups, with waiting if the API limit is reached
def save_documents(store, documents, batch_size=20):
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        ids = [point_id(document.id) for document in batch]
        with_retry(lambda: store.add_documents(batch, ids=ids))
        print(f"  {min(start + batch_size, len(documents))} of {len(documents)} saved")


# Part 6: save all chunks, then test some questions
if __name__ == "__main__":
    with open("data/chunks.json", encoding="utf-8") as file:
        documents = to_documents(json.load(file))

    client = get_client()
    create_collection(client)
    store = get_store(client)

    print("Saving the chunks in Qdrant:")
    save_documents(store, documents)
    total = client.count(COLLECTION).count

    report = [f"Collection: {COLLECTION}", f"Points in Qdrant: {total} (chunks: {len(documents)})"]
    questions = [
        "What is a cybersecurity incident?",
        "What if our cloud provider is down?",
        "Was ist ein Sicherheitsvorfall?",
        "What is the priority of GV.OC-05?",
    ]
    for question in questions:
        results = with_retry(lambda: store.similarity_search_with_score(question, k=3))
        report.append(f"\nQUESTION: {question}")
        for document, score in results:
            text = " ".join(document.page_content.split())[:150]
            report.append(f"  {score:.3f}  page {document.metadata['page']}  {text}...")

    result = "\n".join(report)
    print(result)
    with open("docs/experiments/05-qdrant-output.txt", "w", encoding="utf-8") as file:
        file.write(result)