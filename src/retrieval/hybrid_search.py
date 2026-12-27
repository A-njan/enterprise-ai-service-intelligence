from dotenv import load_dotenv

from src.ingestion.embedder import with_retry
from src.ingestion.store import get_client, get_store
from src.retrieval.keyword_search import KeywordSearch

load_dotenv()

CANDIDATES = 10  # how many chunks each search method gives before merging
RRF_K = 60       # standard RRF constant from the original paper


# Part 1: Reciprocal Rank Fusion: merge ranked lists by rank, not by score
def rrf_merge(ranked_lists, k=5):
    scores, documents = {}, {}
    for ranked in ranked_lists:
        for rank, document in enumerate(ranked, start=1):
            chunk_id = document.metadata["id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
            documents[chunk_id] = document
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [documents[chunk_id] for chunk_id in best]


# Part 2: dense search (meaning) + keyword search (exact words), then merge
class HybridSearch:
    def __init__(self):
        self.store = get_store(get_client())
        self.keywords = KeywordSearch()

    def search(self, question, k=5):
        dense = with_retry(lambda: self.store.similarity_search(question, k=CANDIDATES))
        keyword = self.keywords.search(question, k=CANDIDATES)
        return rrf_merge([dense, keyword], k=k)


# Part 3: quick test with the question that dense search missed
if __name__ == "__main__":
    search = HybridSearch()
    for question in ["What is ID.RA-02 about and what is its priority?",
                     "Does a power outage count as an adverse event?"]:
        pages = [document.metadata["page"] for document in search.search(question)]
        print(f"{question}\n  pages: {pages}")