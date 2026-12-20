"""Step 15, your part: label 40 answers by hand.

Do this BEFORE you see what the judge says, or its opinion will influence yours.
You don't see which setup wrote an answer, so you can't favour one by accident.
Every label is saved at once: stop with q and continue later with the same command.

    uv run label_answers.py
"""

import argparse
import json
import random

from judge import LABEL_COUNT, ROUND, RULES, clean, load_lines, load_rows
from utils.pdf_sets import RESULTS_DIR

KEYS = {"y": "correct", "n": "not correct"}

# We already discussed these questions in detail, so you are not neutral about them.
ALREADY_SEEN = {0, 58, 76, 128, 225, 516, 517, 942, 1300, 1510}


def choose_answers(rows, model):
    """40 random answers, each to a different question. NOT FOUND needs no label.

    We skip every question from round 1, because you have seen the judge's opinion on those.
    """
    round_1 = load_lines(RESULTS_DIR / f"human_labels_{model}.jsonl")
    seen = ALREADY_SEEN | {int(line["id"].split("|")[0]) for line in round_1}
    rows = [row for row in rows if not row["refused"] and row["q_id"] not in seen]
    random.Random(0).shuffle(rows)
    one_per_question = {}
    for row in rows:
        one_per_question.setdefault(row["q_id"], row)
    return list(one_per_question.values())[:LABEL_COUNT]


def save(labels, path):
    text = "".join(json.dumps({"id": i, "label": label}) + "\n" for i, label in labels.items())
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()

    sample = choose_answers(load_rows(args.model), args.model)
    path = RESULTS_DIR / f"human_labels_{args.model}_{ROUND}.jsonl"
    labels = {line["id"]: line["label"] for line in load_lines(path)} if path.exists() else {}

    print(f"\nCompare the model's answer with the correct answer.\n\n{RULES}\n")
    print("Type y (correct), n (not correct), b (back to the last one) or q (save and stop).")

    position = len(labels)
    while position < len(sample):
        row = sample[position]
        print(f"\n{'=' * 80}\n{position + 1} of {len(sample)}\n\nQUESTION\n{row['question']}")
        print(f"\nCORRECT ANSWER\n{row['correct_answer']}\n\nMODEL'S ANSWER\n{clean(row['answer'])}\n")
        key = input("Correct? y / n / b / q: ").strip().lower()
        if key == "q":
            break
        if key == "b" and position > 0:
            position -= 1
            labels.pop(sample[position]["id"])
            save(labels, path)
        elif key in KEYS:
            labels[row["id"]] = KEYS[key]
            save(labels, path)
            position += 1
        else:
            print("Please type one of the letters.")

    counts = {label: list(labels.values()).count(label) for label in KEYS.values()}
    print(f"\nSaved {len(labels)} of {len(sample)} labels to {path}: {counts}")


if __name__ == "__main__":
    main()
