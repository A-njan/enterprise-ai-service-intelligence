import json
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

CHUNKS_FILE = "data/chunks.json"

# CSF codes like GV.PO, ID.RA-02 or RS.MA-05. They must stay ONE word.
CODE_PATTERN = re.compile(r"\b(?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}(?:-\d{2})?\b", re.IGNORECASE)

# Common English words that say nothing about the topic (standard stop-word list)
STOP_WORDS = set("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers him his how i if in into is it its
itself just me more most my no nor not now of off on once only or other our ours out
over own same she should so some such than that the their them then there these they
this those through to too under until up very was we were what when where which while
who whom why will with would you your
""".split())

# A code in the question is the strongest signal, so it counts this many times
CODE_WEIGHT = 3

# Keep only matches with at least 30% of the best score (drop weak, accidental matches)
MIN_SCORE_SHARE = 0.3


# Part 1: turn a text into a list of words; codes are kept whole
# (for questions, code_weight repeats the codes so they count more)
def tokenize(text, code_weight=1):
    codes = [code.lower() for code in CODE_PATTERN.findall(text)] * code_weight
    rest = CODE_PATTERN.sub(" ", text).lower()
    words = [word for word in re.findall(r"\w+", rest) if word not in STOP_WORDS]
    return codes + words


# Part 2: build the BM25 index once from all chunks
class KeywordSearch:
    def __init__(self, chunks_file=CHUNKS_FILE):
        with open(chunks_file, encoding="utf-8") as file:
            self.chunks = json.load(file)
        self.index = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])

    # Part 3: score every chunk for the question and return the best k
    def search(self, question, k=10):
        scores = self.index.get_scores(tokenize(question, code_weight=CODE_WEIGHT))
        best = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:k]
        top_score = scores[best[0]]
        documents = []
        for i in best:
            if scores[i] <= 0 or scores[i] < MIN_SCORE_SHARE * top_score:
                break
            chunk = self.chunks[i]
            metadata = {key: value for key, value in chunk.items() if key != "text"}
            documents.append(Document(page_content=chunk["text"], metadata=metadata))
        return documents