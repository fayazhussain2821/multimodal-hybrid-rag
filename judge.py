"""Step 15: are the answers really correct? A second model judges them.

Reading 644 answers by hand takes too long, so an open model (Phi-4) compares every
answer with the correct one. But a judge can be wrong too. So you first label some
answers yourself (label_answers.py), and we only trust the judge if it agrees with you.

You and the judge follow the same rules, and both see only the question, the correct
answer and the model's answer. Neither can see which setup wrote the answer.

Round 1 used three labels: correct, partly, wrong. The judge failed (kappa 0.29), mostly
because "partly" was too vague. Its labels and verdicts are still in results/.
Round 2 has two labels, clearer rules, and 40 new answers to test the judge on.

    uv run judge.py --prepare    write the prompts for notebooks/judge.ipynb
    uv run judge.py              compare the judge with you, then show the results
"""

import argparse
import json
import re

import numpy as np

from answers import SETUPS, is_not_found
from compare import likely_range
from utils.evaluation import load_questions
from utils.pdf_sets import DATA_DIR, RESULTS_DIR, SCANNED_PDFS

ROUND = 2
LABELS = ["correct", "not correct"]
LABEL_COUNT = 40  # how many answers you label by hand

RULES = """\
An answer is "correct" only if all three are true:
1. It answers the question, and its main point is the same as in the correct answer.
2. It has every number, name or part that the question asks for, and they are right.
3. Nothing in it contradicts the correct answer.
Otherwise it is "not correct". There is no "partly": one wrong number, a wrong
direction (up instead of down) or a missing part makes the answer not correct.

These differences are fine:
- other words, another number format, or normal rounding
- another unit for the same amount, or a unit that the correct answer left out
- extra details that the correct answer does not mention"""

EXAMPLES = """\
- Correct answer "$2,400 million", given answer "$2.4 billion": correct (same amount)
- Correct answer "$2,400", given answer "$2,400 million": correct (the unit was left out)
- Correct answer "It rose from 10% to 15%", given answer "It fell from 10% to 15%": not correct (wrong direction)
- Correct answer "62% said yes, 30% said no", given answer "62% said yes": not correct (a part is missing)"""

PROMPT = """You check answers to questions about documents. Compare the given answer with the correct answer. Trust the correct answer, even if you believe something else.

{rules}

Examples:
{examples}

Question: {question}

Correct answer: {correct_answer}

Given answer: {answer}

First explain your decision in one short sentence. Then write on a new line:
Verdict: correct or not correct"""

# The same limits as in round 1. Below them, we do not use the judge.
MIN_AGREEMENT = 0.80  # how often it gives the same label as you
MIN_KAPPA = 0.60  # the same, after removing lucky agreement


# --------------------------------------------------------------
# Part 1: What you and the judge get to see
# --------------------------------------------------------------


def clean(answer):
    """Remove the source (answers.py checks it) and repeated lines."""
    lines = [re.sub(r"(?i)\bsource:.*", "", line).strip() for line in answer.splitlines()]
    lines = [re.sub(r"^Answer:\s*", "", line) for line in lines]
    return "\n".join(dict.fromkeys(line for line in lines if line))


def answer_id(row):
    return f"{row['q_id']}|{row['setup']}"


def load_rows(model):
    """All answers. NOT FOUND needs no judge: every question has an answer, so it is not correct."""
    path = RESULTS_DIR / f"answers_{model}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run answers.py first.")
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["id"] = answer_id(row)
        row["refused"] = is_not_found(row["answer"])
    return rows


def write_prompts(rows, path):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            prompt = PROMPT.format(
                rules=RULES,
                examples=EXAMPLES,
                question=row["question"],
                correct_answer=row["correct_answer"],
                answer=clean(row["answer"]),
            )
            file.write(json.dumps({"id": row["id"], "prompt": prompt}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} prompts to {path}")


# --------------------------------------------------------------
# Part 2: Read the verdicts
# --------------------------------------------------------------


def read_verdict(reply):
    """The last "Verdict: ..." in the reply, or None if the judge did not give one."""
    found = re.findall(r"verdict:\W*(not correct|incorrect|correct)\b", reply.lower())
    if not found:
        return None
    return "correct" if found[-1] == "correct" else "not correct"


def load_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def add_verdicts(rows, path):
    replies = {line["id"]: line["reply"] for line in load_lines(path)}
    to_judge = {row["id"] for row in rows if not row["refused"]}
    if set(replies) != to_judge:
        raise SystemExit(
            f"{path} does not fit these answers: {len(to_judge - set(replies))} are missing "
            f"and {len(set(replies) - to_judge)} do not belong here."
        )
    unclear = []
    for row in rows:
        row["judge_reply"] = replies.get(row["id"])
        row["verdict"] = "not correct" if row["refused"] else read_verdict(row["judge_reply"])
        if row["verdict"] is None:
            unclear.append(row["id"])
            row["verdict"] = "not correct"  # the careful choice: never count an unclear answer as correct
    print(f"Verdicts: {len(to_judge)} from the judge, {len(rows) - len(to_judge)} NOT FOUND")
    print(f"Replies without a clear verdict (counted as not correct): {len(unclear)} {unclear[:5]}")


# --------------------------------------------------------------
# Part 3: Does the judge agree with you?
# --------------------------------------------------------------


def kappa(yours, judges):
    """Cohen's kappa: 0 means no better than guessing, 1 means always the same label."""
    same = np.mean([a == b for a, b in zip(yours, judges, strict=True)])
    by_luck = sum(yours.count(label) * judges.count(label) for label in LABELS) / len(yours) ** 2
    return 1.0 if by_luck == 1 else (same - by_luck) / (1 - by_luck)


def check_judge(rows, human_labels):
    """Compare the judge with you, and say whether we may trust it."""
    verdicts = {row["id"]: row["verdict"] for row in rows}
    yours = [label["label"] for label in human_labels]
    judges = [verdicts[label["id"]] for label in human_labels]
    agreement = float(np.mean([a == b for a, b in zip(yours, judges, strict=True)]))
    score = kappa(yours, judges)

    print(f"\n=== You and the judge, on {len(yours)} answers ===")
    print(f"  {'':<18}" + "".join(f"{'judge: ' + label:>20}" for label in LABELS))
    for mine in LABELS:
        counts = [sum(a == mine and b == label for a, b in zip(yours, judges)) for label in LABELS]
        print(f"  {'you: ' + mine:<18}" + "".join(f"{count:>20}" for count in counts))
    print(f"\n  Same label:                {agreement:.0%}  (we need {MIN_AGREEMENT:.0%})")
    print(f"  Kappa:                     {score:.2f} (we need {MIN_KAPPA:.2f})")
    print(f"  Share of correct answers:  you {yours.count('correct') / len(yours):.0%}, ", end="")
    print(f"judge {judges.count('correct') / len(judges):.0%}")

    trusted = bool(agreement >= MIN_AGREEMENT and score >= MIN_KAPPA)
    print(f"  -> {'We can use this judge.' if trusted else 'Do NOT use this judge yet.'}")

    print("\n  Where you disagree:")
    by_id = {row["id"]: row for row in rows}
    for label, verdict in zip(human_labels, judges, strict=True):
        if label["label"] != verdict:
            row = by_id[label["id"]]
            print(f"\n  - q_id {row['q_id']} | you: {label['label']}, judge: {verdict}")
            print(f"    Question: {row['question'][:200]}")
            print(f"    Correct:  {row['correct_answer'][:200]}")
            print(f"    Answer:   {clean(row['answer'])[:300]}")
            print(f"    Judge:    {(row['judge_reply'] or '').strip()}")
    return {"answers": len(yours), "agreement": agreement, "kappa": float(score), "trusted": trusted}


# --------------------------------------------------------------
# Part 4: The results
# --------------------------------------------------------------


def show_results(rows, questions):
    by_id = {row["id"]: row["verdict"] for row in rows}
    scanned = np.array([q["doc_name"] in SCANNED_PDFS for q in questions])
    correct = {
        setup: np.array([by_id[f"{q['q_id']}|{setup}"] == "correct" for q in questions], dtype=float)
        for setup in SETUPS
    }

    print(f"\n=== Are the answers correct? {len(questions)} questions ===")
    print(f"  {'setup':<14}" + "".join(f"{label:>13}" for label in LABELS) + f"{'readable':>12}{'scanned':>10}")
    for setup in SETUPS:
        verdicts = [row["verdict"] for row in rows if row["setup"] == setup]
        shares = "".join(f"{verdicts.count(label) / len(verdicts):>13.1%}" for label in LABELS)
        hits = [f"{correct[setup][group].sum():.0f}/{group.sum()}" for group in (~scanned, scanned)]
        print(f"  {setup:<14}{shares}{hits[0]:>12}{hits[1]:>10}")

    print("\n  Change in the share of correct answers")
    for a, b in [("page_text", "page_images"), ("page_images", "gold_images")]:
        for name, group in [("all", scanned | True), ("readable only", ~scanned)]:
            change = (correct[b] - correct[a])[group]
            low, high = likely_range(change)
            verdict = "could be luck" if low <= 0 <= high else "clear difference"
            print(
                f"  {a + ' -> ' + b:<28}{name:<15}{100 * change.mean():>+6.1f}"
                f"   {100 * low:+.1f} to {100 * high:+.1f}  ({verdict})"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen2.5-VL-3B-Instruct", help="the model that wrote the answers")
    parser.add_argument("--judge", default="phi-4")
    parser.add_argument("--prepare", action="store_true", help="write the prompts for Colab")
    args = parser.parse_args()

    rows = load_rows(args.model)
    if args.prepare:
        write_prompts([row for row in rows if not row["refused"]], DATA_DIR / f"judge_prompts_{ROUND}.jsonl")
        return

    verdicts = DATA_DIR / f"verdicts_{args.judge}_{ROUND}.jsonl"
    labels = RESULTS_DIR / f"human_labels_{args.model}_{ROUND}.jsonl"
    for path, step in [(labels, "Run label_answers.py first."), (verdicts, "Run notebooks/judge.ipynb on Colab.")]:
        if not path.exists():
            raise SystemExit(f"{path} is missing. {step}")

    human_labels = load_lines(labels)
    if len(human_labels) < LABEL_COUNT:
        raise SystemExit(f"Only {len(human_labels)} of {LABEL_COUNT} labels. Finish label_answers.py first.")

    add_verdicts(rows, verdicts)
    agreement = check_judge(rows, human_labels)
    show_results(rows, load_questions())
    if not agreement["trusted"]:
        print("\n  The judge did not pass our check, so do not draw conclusions from this table.")

    report = {"model": args.model, "judge": args.judge, "agreement_with_human": agreement, "answers": rows}
    path = RESULTS_DIR / f"judged_{args.model}_by_{args.judge}_{ROUND}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
