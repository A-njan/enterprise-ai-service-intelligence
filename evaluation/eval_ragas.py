import asyncio
import json
import os

# RAGAS sends anonymous usage data to its makers by default; we switch that off
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import FactualCorrectness, Faithfulness

from src.generation.answer import LLM_NAME

load_dotenv()

DETAILS_FILE = "docs/experiments/11-answer-eval-details.json"  # answers saved by eval_answers.py
REPORT_FILE = "docs/experiments/12-ragas-eval.txt"
JUDGE_NAME = LLM_NAME

# Our own judge says "correct" or not; RAGAS gives a number from 0 to 1.
# A RAGAS score at or above this line counts as "correct" when we compare the two judges.
CORRECT_LINE = 0.7


# Part 1: the two RAGAS metrics, both use an LLM as judge
def make_metrics():
    # RAGAS limits gpt-6 answers to 1024 tokens by default; that can cut its JSON off
    llm = llm_factory(JUDGE_NAME, client=AsyncOpenAI(), max_tokens=4096)
    faithfulness = Faithfulness(llm=llm)
    # mode="recall": how many facts of the REFERENCE answer appear in the response.
    # Extra true details in the response are not punished (same rule as our own judge).
    correctness = FactualCorrectness(llm=llm, mode="recall")
    return faithfulness, correctness


# Part 2: grade every saved answer, one after another
async def grade_all(items, faithfulness, correctness):
    for item in items:
        faith = await faithfulness.ascore(user_input=item["question"], response=item["answer"],
                                          retrieved_contexts=item["contexts"])
        correct = await correctness.ascore(response=item["answer"], reference=item["answer_reference"])
        item["ragas_faithfulness"], item["ragas_correctness"] = faith.value, correct.value
        print(f"  {item['id']:>2} [{item['type']}] faithfulness={faith.value:.2f}  correctness={correct.value:.2f}")


# Part 3: how often do the two judges agree?
def agreement(items, ours, theirs):
    same = [i for i in items if ours(i) == theirs(i)]
    return len(same) / len(items), [i for i in items if ours(i) != theirs(i)]


def average(values):
    values = list(values)
    return sum(values) / len(values) if values else 0


# Part 4: load the answers, grade them with RAGAS, compare with our judge, write the report
if __name__ == "__main__":
    with open(DETAILS_FILE, encoding="utf-8") as file:
        results = json.load(file)
    with open("evaluation/test_questions.json", encoding="utf-8") as file:
        references = {q["id"]: q["answer"] for q in json.load(file)}

    # Only answered questions can be graded; refusals and no_answer questions are skipped
    items = [r for r in results if r["type"] != "no_answer" and not r["refused"]]
    for item in items:
        item["answer_reference"] = references[item["id"]]

    faithfulness, correctness = make_metrics()
    asyncio.run(grade_all(items, faithfulness, correctness))

    faith_rate, faith_diff = agreement(items, lambda i: i["faithful"],
                                       lambda i: i["ragas_faithfulness"] >= 1.0)
    correct_rate, correct_diff = agreement(items, lambda i: i["correctness"] == "correct",
                                           lambda i: i["ragas_correctness"] >= CORRECT_LINE)

    report = [f"RAGAS evaluation (judge {JUDGE_NAME}) on the same {len(items)} saved answers", "",
              f"RAGAS faithfulness (average 0-1):      {average(i['ragas_faithfulness'] for i in items):.2f}",
              f"RAGAS factual correctness, recall:     {average(i['ragas_correctness'] for i in items):.2f}",
              "",
              "AGREEMENT WITH OUR OWN JUDGE:",
              f"  faithfulness (ours: faithful, RAGAS: score = 1.0):          {faith_rate:.0%}",
              f"  correctness  (ours: correct, RAGAS: score >= {CORRECT_LINE}):        {correct_rate:.0%}",
              "", "DISAGREEMENTS (read these yourself to decide who is right):"]
    for item in faith_diff:
        report.append(f"  {item['id']:>2} faithfulness: ours={item['faithful']}, RAGAS={item['ragas_faithfulness']:.2f}"
                      f"  | {item['question']}")
    for item in correct_diff:
        report.append(f"  {item['id']:>2} correctness: ours={item['correctness']}, RAGAS={item['ragas_correctness']:.2f}"
                      f"  | {item['question']}")

    text = "\n".join(report)
    print("\n" + text)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    print(f"\nSaved: {REPORT_FILE}")