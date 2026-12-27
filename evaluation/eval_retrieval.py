import json
import sys

from dotenv import load_dotenv

from src.ingestion.embedder import with_retry
from src.ingestion.store import get_client, get_store
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.keyword_search import KeywordSearch

load_dotenv()

QUESTIONS_FILE = "evaluation/test_questions.json"
REPORT_FILES = {
    "dense": "docs/experiments/07-retrieval-eval.txt",
    "keyword": "docs/experiments/08-retrieval-eval-keyword.txt",
    "hybrid": "docs/experiments/09-retrieval-eval-hybrid.txt",
}
K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)


# Part 1: find the rank (1, 2, 3...) of the first chunk from a correct page
def first_correct_rank(found_pages, correct_pages):
    for rank, page in enumerate(found_pages, start=1):
        if page in correct_pages:
            return rank
    return None


# Part 2: choose the search method:
# "dense" = meaning only, "keyword" = BM25 only, "hybrid" = both merged with RRF
def make_search(mode):
    if mode == "keyword":
        keywords = KeywordSearch()
        return lambda question: keywords.search(question, k=MAX_K)
    if mode == "hybrid":
        hybrid = HybridSearch()
        return lambda question: hybrid.search(question, k=MAX_K)
    store = get_store(get_client())
    return lambda question: with_retry(lambda: store.similarity_search(question, k=MAX_K))


# Part 3: search once per question with k=10 and remember the pages found
def run_search(search, questions):
    results = []
    for item in questions:
        documents = search(item["question"])
        found_pages = [document.metadata["page"] for document in documents]
        rank = first_correct_rank(found_pages, item["pages"])
        results.append({**item, "found_pages": found_pages, "rank": rank})
        print(f"  {item['id']:>2}  rank={rank}  {item['question'][:60]}")
    return results


# Part 4: Recall@k = share of questions with a correct page in the top k
def recall_at(results, k):
    hits = [r for r in results if r["rank"] is not None and r["rank"] <= k]
    return len(hits) / len(results)


# Part 5: MRR = average of 1/rank (0 if no correct page in the top 10)
def mrr(results):
    return sum(1 / r["rank"] if r["rank"] else 0 for r in results) / len(results)


def score_line(name, results):
    recalls = "  ".join(f"R@{k}={recall_at(results, k):.2f}" for k in K_VALUES)
    return f"{name:<12} n={len(results):>2}  {recalls}  MRR={mrr(results):.2f}"


# Part 6: run everything and write the report
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dense"
    if mode not in REPORT_FILES:
        sys.exit("Use: python -m evaluation.eval_retrieval dense   (or keyword, or hybrid)")

    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        all_questions = json.load(file)

    # Questions with no answer have no correct page, so retrieval scores skip them.
    # They are tested later with the LLM ("I don't know").
    questions = [q for q in all_questions if q["pages"]]
    print(f"Searching {len(questions)} questions...")
    results = run_search(make_search(mode), questions)

    methods = {"dense": "Voyage 4 + Qdrant", "keyword": "BM25, codes kept whole",
               "hybrid": "Voyage 4 + Qdrant + BM25, merged with RRF"}
    report = [f"Retrieval evaluation, mode: {mode} ({methods[mode]})", ""]
    report.append(score_line("ALL", results))
    for question_type in ["normal", "paraphrase", "code", "german"]:
        group = [r for r in results if r["type"] == question_type]
        report.append(score_line(question_type, group))

    report.append("\nMISSES (no correct page in the top 5):")
    for r in results:
        if r["rank"] is None or r["rank"] > 5:
            report.append(f"  {r['id']:>2} [{r['type']}] {r['question']}")
            report.append(f"      correct pages {r['pages']}, found {r['found_pages'][:5]}")

    report.append("\nALL QUESTIONS:")
    for r in results:
        report.append(f"  {r['id']:>2} rank={r['rank']}  correct={r['pages']}  found={r['found_pages']}")

    text = "\n".join(report)
    print("\n" + text)
    with open(REPORT_FILES[mode], "w", encoding="utf-8") as file:
        file.write(text + "\n")
    print(f"\nSaved: {REPORT_FILES[mode]}")