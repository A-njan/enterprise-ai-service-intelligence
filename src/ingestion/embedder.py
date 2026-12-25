import json
import time

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_voyageai import VoyageAIEmbeddings
from voyageai.error import RateLimitError, ServiceUnavailableError, Timeout

load_dotenv()

# To use another model, change only this line and run the file again
MODEL_NAME = "voyage-4"


# Part 1: turn our chunks into LangChain documents (text + labels)
def to_documents(chunks):
    return [
        Document(
            id=chunk["id"],
            page_content=chunk["text"],
            metadata={key: value for key, value in chunk.items() if key != "text"},
        )
        for chunk in chunks
    ]


# Part 2: if the API is busy or the limit is reached, wait and try again
def with_retry(task, tries=8, wait=25):
    for attempt in range(1, tries + 1):
        try:
            return task()
        except (RateLimitError, ServiceUnavailableError, Timeout):
            if attempt == tries:
                raise
            print(f"  API limit reached, waiting {wait} seconds (try {attempt} of {tries})...")
            time.sleep(wait)


# Part 3: embed the documents in small groups and add them to the store
def build_store(documents, batch_size=20):
    store = InMemoryVectorStore(VoyageAIEmbeddings(model=MODEL_NAME, batch_size=batch_size))
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        with_retry(lambda: store.add_documents(batch))
        print(f"  {min(start + batch_size, len(documents))} of {len(documents)} done")
    return store


# Part 4: embed all chunks, save the store and try some questions
if __name__ == "__main__":
    with open("data/chunks.json", encoding="utf-8") as file:
        documents = to_documents(json.load(file))

    print("Embedding the chunks:")
    store = build_store(documents)
    store.dump("data/vector_store.json")

    report = [f"Model: {MODEL_NAME}", f"Documents embedded: {len(documents)}"]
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
    with open("docs/experiments/04-embedding-output.txt", "w", encoding="utf-8") as file:
        file.write(result)