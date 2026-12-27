import json
import re
from typing import List, Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.generation.answer import LLM_NAME, TOP_K, build_rag, format_sources

load_dotenv()

QUESTIONS_FILE = "evaluation/test_questions.json"
REPORT_FILE = "docs/experiments/11-answer-eval.txt"
DETAILS_FILE = "docs/experiments/11-answer-eval-details.json"
REFUSAL = "I don't know"

# The judge model. Using the same model as the assistant is cheaper but can be
# a little too kind to its own answers ("self-preference bias").
JUDGE_NAME = LLM_NAME


# Part 1: the shape of the judge's answers (the LLM must fill these fields)
class CorrectnessVerdict(BaseModel):
    verdict: Literal["correct", "partial", "wrong"]
    reason: str = Field(description="One short sentence")


class FaithfulnessVerdict(BaseModel):
    faithful: bool
    unsupported_claims: List[str] = Field(description="Facts in the answer not found in the sources")


# Part 2: the judge's instructions
CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade answers of an IT support assistant.\n"
     "Compare the ASSISTANT ANSWER with the REFERENCE ANSWER.\n"
     "correct = same key facts (other words, other language or extra true details are fine)\n"
     "partial = some key facts right, some missing\n"
     "wrong = key facts wrong or missing, or the assistant refused to answer"),
    ("human", "QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nASSISTANT ANSWER: {answer}"),
])

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You check an answer for hallucinations.\n"
     "faithful = true only if EVERY fact in the ANSWER is supported by the SOURCES.\n"
     "List every fact that is not in the sources. Ignore the citation tags themselves.\n"
     "Translation into another language is fine if the meaning is the same."),
    ("human", "SOURCES:\n{sources}\n\nANSWER: {answer}"),
])


# Part 3: simple rule-based checks (no LLM needed)
def is_refusal(answer):
    return REFUSAL.lower() in answer.lower()


def cited_pages(answer):
    pages = set()
    for tag in re.findall(r"\[[^\]]*guide\.pdf[^\]]*\]", answer):
        pages.update(int(number) for number in re.findall(r"\d+", tag))
    return sorted(pages)


# Part 4: run one question through the assistant and grade it
def evaluate_one(item, search, chain, correctness_judge, faithfulness_judge):
    documents = search.search(item["question"], k=TOP_K)
    sources = format_sources(documents)
    answer = chain.invoke({"context": sources, "question": item["question"]})
    retrieved = sorted({document.metadata["page"] for document in documents})
    cited = cited_pages(answer)
    result = {**item, "answer": answer, "retrieved_pages": retrieved, "cited_pages": cited,
              "refused": is_refusal(answer),
              "contexts": [document.page_content for document in documents]}  # saved for RAGAS

    if item["type"] == "no_answer":
        return result  # the only thing that matters here is the refusal

    result["cites_correct_page"] = any(page in item["pages"] for page in cited)
    result["citations_valid"] = all(page in retrieved for page in cited)
    if result["refused"]:
        result["correctness"], result["faithful"] = "wrong", True
        result["reason"], result["unsupported_claims"] = "Refused to answer", []
        return result

    correctness = correctness_judge.invoke(
        {"question": item["question"], "reference": item["answer"], "answer": answer})
    faithfulness = faithfulness_judge.invoke({"sources": sources, "answer": answer})
    result["correctness"], result["reason"] = correctness.verdict, correctness.reason
    result["faithful"] = faithfulness.faithful
    result["unsupported_claims"] = faithfulness.unsupported_claims
    return result


# Part 5: turn all results into scores
def share(values):
    values = list(values)
    return sum(values) / len(values) if values else 0


def summary(results):
    answerable = [r for r in results if r["type"] != "no_answer"]
    no_answer = [r for r in results if r["type"] == "no_answer"]
    points = {"correct": 1, "partial": 0.5, "wrong": 0}
    lines = [
        f"Correctness (correct=1, partial=0.5): {share(points[r['correctness']] for r in answerable):.2f}",
        f"  correct / partial / wrong: "
        + " / ".join(str(sum(r['correctness'] == v for r in answerable)) for v in points),
        f"Faithfulness (no made-up facts):    {share(r['faithful'] for r in answerable):.2f}",
        f"Cites a correct page:               {share(r['cites_correct_page'] for r in answerable):.2f}",
        f"All citations from retrieved pages: {share(r['citations_valid'] for r in answerable):.2f}",
        f"False refusals (answerable, said I don't know): {sum(r['refused'] for r in answerable)} of {len(answerable)}",
        f"Correct refusals (no_answer, said I don't know): {sum(r['refused'] for r in no_answer)} of {len(no_answer)}",
    ]
    for question_type in ["normal", "paraphrase", "code", "german"]:
        group = [r for r in answerable if r["type"] == question_type]
        lines.append(f"  {question_type:<11} correctness={share(points[r['correctness']] for r in group):.2f}"
                     f"  faithful={share(r['faithful'] for r in group):.2f}")
    return lines


# Part 6: run all 50 questions and write the report
if __name__ == "__main__":
    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        questions = json.load(file)

    search, chain = build_rag()
    judge = ChatOpenAI(model=JUDGE_NAME)
    correctness_judge = CORRECTNESS_PROMPT | judge.with_structured_output(CorrectnessVerdict)
    faithfulness_judge = FAITHFULNESS_PROMPT | judge.with_structured_output(FaithfulnessVerdict)

    results = []
    for item in questions:
        result = evaluate_one(item, search, chain, correctness_judge, faithfulness_judge)
        results.append(result)
        print(f"  {item['id']:>2} [{item['type']}] {result.get('correctness', 'refused' if result['refused'] else 'ANSWERED')}")

    report = [f"Answer evaluation: assistant {LLM_NAME}, judge {JUDGE_NAME}, hybrid search, k={TOP_K}", ""]
    report += summary(results)

    report.append("\nPROBLEMS TO REVIEW:")
    for r in results:
        problems = []
        if r["type"] == "no_answer" and not r["refused"]:
            problems.append("should have refused")
        if r["type"] != "no_answer":
            if r["correctness"] != "correct":
                problems.append(f"{r['correctness']}: {r['reason']}")
            if not r["faithful"]:
                problems.append(f"unsupported: {r['unsupported_claims']}")
            if not r["citations_valid"]:
                problems.append(f"cited page not retrieved: cited {r['cited_pages']}, retrieved {r['retrieved_pages']}")
        if problems:
            report.append(f"  {r['id']:>2} [{r['type']}] {r['question']}")
            report += [f"      - {problem}" for problem in problems]

    text = "\n".join(report)
    print("\n" + text)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    with open(DETAILS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"\nSaved: {REPORT_FILE} and {DETAILS_FILE}")