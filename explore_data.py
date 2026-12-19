"""Step 2: look at the MMDocRAG questions before building any search.

Every line of the file is one question about one PDF. It also tells us the
"gold" evidence: the exact text, table or figure that contains the answer, and
its page. That is how we will check later whether our search found the right page.

Dataset: https://huggingface.co/datasets/MMDocIR/MMDocRAG
"""

import json
from collections import Counter
from pathlib import Path

DATA_FILE = Path("data/mmdocrag/dev_15.jsonl")


# --------------------------------------------------------------
# Part 1: Load the questions
# --------------------------------------------------------------

with DATA_FILE.open(encoding="utf-8") as file:
    questions = [json.loads(line) for line in file]

print("Questions:", len(questions))
print("PDFs:     ", len({q["doc_name"] for q in questions}))


# --------------------------------------------------------------
# Part 2: Look closely at one question
# --------------------------------------------------------------


def gold_evidence(question):
    """Return the text, table and figure quotes that contain the answer."""
    quotes = question["text_quotes"] + question["img_quotes"]
    return [quote for quote in quotes if quote["quote_id"] in question["gold_quotes"]]


example = questions[0]
print("\n--- One example ---")
print("PDF:     ", example["doc_name"])
print("Question:", example["question"])
print("Answer:  ", example["answer_short"])
print("Evidence:")
for quote in gold_evidence(example):
    # Tables and figures are images, so they have a description instead of text.
    content = quote.get("text") or quote.get("img_description") or ""
    print(f"  page_id={quote['page_id']}  type={quote['type']}  {' '.join(content.split())[:90]}...")


# --------------------------------------------------------------
# Part 3: What kind of PDFs are there?
# --------------------------------------------------------------


def show_counts(title, values):
    print(f"\n--- {title} ---")
    for name, count in Counter(values).most_common():
        print(f"  {name:<35} {count:>5}  {count / len(questions):>4.0%}")


show_counts("Questions per type of PDF", [q["domain"] for q in questions])


# --------------------------------------------------------------
# Part 4: Where is the answer: in text, or in a table or figure?
# --------------------------------------------------------------


def evidence_kind(question):
    kinds = {"text" if quote["type"] == "text" else "visual" for quote in gold_evidence(question)}
    if kinds == {"text", "visual"}:
        return "both"
    if kinds == {"text"}:
        return "text only"
    if kinds == {"visual"}:
        return "table/figure only"
    return "no evidence given"


show_counts("Where the answer is", [evidence_kind(q) for q in questions])


# --------------------------------------------------------------
# Part 5: How many pages does one answer need?
# --------------------------------------------------------------

show_counts(
    "Pages needed for one answer",
    [f"{len({quote['page_id'] for quote in gold_evidence(q)})} page(s)" for q in questions],
)
