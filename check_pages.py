"""Step 3b: can we trust the page numbers in the answer key?

Every score later depends on them. If page_id is off by one, good search would
look bad. So we take each gold TEXT quote and test which PDF page contains it:
the page before page_id, page_id itself, or the page after.
"""

import json
import re
from pathlib import Path

import pymupdf

QUESTIONS = Path("data/mmdocrag/questions_10pdfs.jsonl")
PDF_DIR = Path("data/mmdocrag/pdfs")


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


# --------------------------------------------------------------
# Part 1: Read the text of every page
# --------------------------------------------------------------

page_words = {}  # PDF name -> one set of words per page
print(f"{'pages':>6} {'no text':>8}  PDF")
for path in sorted(PDF_DIR.glob("*.pdf")):
    with pymupdf.open(path) as pdf:
        page_words[path.stem] = [words(page.get_text()) for page in pdf]
    pages = page_words[path.stem]
    # A page with almost no text is probably a picture: BM25 cannot search it.
    no_text = sum(len(page) < 10 for page in pages)
    print(f"{len(pages):>6} {no_text:>8}  {path.stem}")
print(f"{sum(len(pages) for pages in page_words.values()):>6}           in total")


# --------------------------------------------------------------
# Part 2: Which page contains each gold text quote?
# --------------------------------------------------------------

quotes = set()  # a set, because several questions can share the same quote
for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
    question = json.loads(line)
    for quote in question["text_quotes"]:
        if quote["quote_id"] in question["gold_quotes"] and len(words(quote["text"])) >= 10:
            quotes.add((question["doc_name"], quote["page_id"], quote["text"]))

print(f"\nChecking {len(quotes)} gold text quotes")
for shift, label in [(-1, "the page before"), (0, "page_id itself"), (1, "the page after")]:
    overlaps = []
    for name, page_id, text in quotes:
        index = page_id + shift  # PyMuPDF also counts pages from 0
        pages = page_words[name]
        found = pages[index] if 0 <= index < len(pages) else set()
        overlaps.append(len(words(text) & found) / len(words(text)))
    print(f"  {label:<16} contains {sum(overlaps) / len(overlaps):>4.0%} of the quote's words on average")
