"""Step 14: look at the answers the model wrote (notebooks/answers.ipynb).

Every question has four answers: without pages, with page text, with page pictures,
and with pictures of the correct pages. Here we do only the checks that need no
judgement. Whether an answer is really CORRECT is a harder question for the next step.

    uv run answers.py              the table
    uv run answers.py --show 5     also print 5 random questions with all their answers
"""

import argparse
import json
import random
import re
import statistics

import numpy as np

from compare import likely_range
from utils.evaluation import load_questions
from utils.pdf_sets import DATA_DIR, QUESTIONS, RESULTS_DIR, SCANNED_PDFS

SETUPS = ["no_pages", "page_text", "page_images", "gold_images"]
SEARCHED = {"page_text", "page_images"}  # these get pages that can be wrong


# --------------------------------------------------------------
# Part 1: Load the answers and the answer key
# --------------------------------------------------------------


def load_answer_key():
    with QUESTIONS.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    return {row["q_id"]: row["answer_short"] for row in rows}


def load_answers(model, questions):
    path = DATA_DIR / f"answers_{model}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run notebooks/answers.ipynb first.")
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    answers = {(row["q_id"], row["setup"]): row for row in rows}
    expected = {(q["q_id"], setup) for q in questions for setup in SETUPS}
    if set(answers) != expected:
        raise SystemExit(
            f"{path} does not fit this PDF set: {len(expected - set(answers))} answers are "
            f"missing and {len(set(answers) - expected)} do not belong here."
        )
    return answers


# --------------------------------------------------------------
# Part 2: Checks that need no judgement
# --------------------------------------------------------------


def is_not_found(answer):
    return "not found" in answer.lower()[:40]


def numbers(text):
    """All numbers in a text: "$5,646 million (2021)" gives {5646.0}.

    We skip years, because they rarely are the answer, and numbers inside names like CTB5.
    """
    found = re.findall(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?", text)
    years = {n for n in found if re.fullmatch(r"(19|20)\d\d", n)}
    return {float(n.replace(",", "")) for n in found if n not in years}


def number_score(answer, correct_answer, question):
    """Which share of the correct numbers is in the answer? None if there are none to find.

    Numbers that are already in the question don't count.
    """
    wanted = numbers(correct_answer) - numbers(question)
    return len(wanted & numbers(answer)) / len(wanted) if wanted else None


def cites_gold_page(row, gold_pages):
    """Does "Source: page 2" point to a correct page? If it names several, the first one counts."""
    if is_not_found(row["answer"]):
        return False  # no answer, so there is nothing to give a source for
    cited = re.findall(r"source:\D*(\d+)", row["answer"].lower())
    if not cited or not 1 <= int(cited[-1]) <= len(row["pages"]):
        return False
    return tuple(row["pages"][int(cited[-1]) - 1]) in set(gold_pages)


def check(row, q, correct_answer):
    return {
        "numbers": number_score(row["answer"], correct_answer, q["question"]),
        "not_found": is_not_found(row["answer"]),
        "good_source": cites_gold_page(row, q["gold_pages"]) if row["setup"] in SEARCHED else None,
    }


# --------------------------------------------------------------
# Part 3: Show and save
# --------------------------------------------------------------


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def print_table(rows):
    with_numbers = sum(r["checks"]["numbers"] is not None for r in rows) // len(SETUPS)
    print(f"  {'setup':<14}{'numbers':>10}{'not found':>12}{'good source':>14}{'tokens':>9}{'seconds':>9}")
    for setup in SETUPS:
        group = [r for r in rows if r["setup"] == setup]
        shares = [mean(r["checks"][name] for r in group) for name in ("numbers", "not_found", "good_source")]
        numbers_, not_found, source = ["-" if s is None else f"{s:.1%}" for s in shares]
        tokens = statistics.median(r["input_tokens"] for r in group)
        seconds = statistics.median(r["seconds"] for r in group)
        print(f"  {setup:<14}{numbers_:>10}{not_found:>12}{source:>14}{tokens:>9.0f}{seconds:>9.1f}")
    print(f"\n  numbers      share of the correct numbers that are in the answer ({with_numbers} questions)")
    print("  not found    the model said that it can't find the answer")
    print("  good source  the model named a page that really contains the evidence")
    print("  tokens, seconds   the middle value (median) for one question")


def print_changes(rows, questions):
    """Compare the numbers score question by question, also for readable and scanned PDFs."""
    scores = {(r["q_id"], r["setup"]): r["checks"]["numbers"] for r in rows}
    questions = [q for q in questions if scores[q["q_id"], SETUPS[0]] is not None]
    values = {s: np.array([scores[q["q_id"], s] for q in questions]) for s in SETUPS}
    scanned = np.array([q["doc_name"] in SCANNED_PDFS for q in questions])
    groups = {"all": scanned | True, "readable": ~scanned, "scanned": scanned}

    print("\n  Numbers score" + "".join(f"{f'{name} ({g.sum()})':>16}" for name, g in groups.items()))
    for setup in SETUPS:
        print(f"  {setup:<13}" + "".join(f"{values[setup][g].mean():>16.1%}" for g in groups.values()))

    print("\n  Change in the numbers score, with its 95% range")
    for a, b in [("page_text", "page_images"), ("page_images", "gold_images")]:
        for name, group in groups.items():
            change = (values[b] - values[a])[group]
            low, high = likely_range(change)
            verdict = "could be luck" if low <= 0 <= high else "clear difference"
            print(
                f"  {a + ' -> ' + b:<28}{name:<10}{100 * change.mean():>+6.1f}"
                f"   {100 * low:+.1f} to {100 * high:+.1f}  ({verdict})"
            )


def show_examples(questions, answers, answer_key, count):
    for q in random.Random(0).sample(questions, count):
        print(f"\n{'=' * 80}\nq_id {q['q_id']} | {q['doc_name']}\nQUESTION: {q['question']}")
        print(f"CORRECT:  {answer_key[q['q_id']]}")
        for setup in SETUPS:
            print(f"\n  [{setup}] {answers[q['q_id'], setup]['answer']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--show", type=int, default=0, metavar="N", help="print N random questions")
    args = parser.parse_args()

    questions = load_questions()
    answer_key = load_answer_key()
    answers = load_answers(args.model, questions)
    rows = [
        {
            **answers[q["q_id"], setup],
            "question": q["question"],
            "correct_answer": answer_key[q["q_id"]],
            "checks": check(answers[q["q_id"], setup], q, answer_key[q["q_id"]]),
        }
        for q in questions
        for setup in SETUPS
    ]

    print(f"\n=== {args.model} | {len(questions)} questions ===")
    print_table(rows)
    print_changes(rows, questions)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"answers_{args.model}.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    show_examples(questions, answers, answer_key, min(args.show, len(questions)))


if __name__ == "__main__":
    main()
