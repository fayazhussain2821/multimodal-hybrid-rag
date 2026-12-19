"""Step 4: cut the PDFs into small pieces of text ("chunks") that we can search.

A whole page mixes many topics, so we search smaller pieces instead. Each chunk
remembers its PDF and page. That lets us cite the source and check the answer key.
"""

import json
import statistics
from pathlib import Path

import pymupdf

QUESTIONS = Path("data/mmdocrag/questions_10pdfs.jsonl")
PDF_DIR = Path("data/mmdocrag/pdfs")
CHUNKS = Path("data/mmdocrag/chunks.jsonl")

CHUNK_WORDS = 200  # longest chunk
OVERLAP_WORDS = 40  # words repeated in the next chunk, so a sentence cut in two is not lost
MIN_PAGE_WORDS = 10  # same rule as check_pages.py: fewer words means "no text"


# --------------------------------------------------------------
# Part 1: Cut one page into overlapping chunks
# --------------------------------------------------------------


def split_page(text):
    """Chunks never cross a page border, so every chunk has exactly one page number."""
    words = text.split()
    if len(words) < MIN_PAGE_WORDS:
        return []
    chunks = []
    start = 0
    while True:
        chunks.append(" ".join(words[start : start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            return chunks
        start += CHUNK_WORDS - OVERLAP_WORDS


# --------------------------------------------------------------
# Part 2: Do it for every page of every PDF
# --------------------------------------------------------------


def build_chunks():
    chunks = []
    for path in sorted(PDF_DIR.glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            for page_id, page in enumerate(pdf):  # counts from 0, like the answer key
                for number, text in enumerate(split_page(page.get_text())):
                    chunks.append(
                        {
                            "chunk_id": f"{path.stem}_p{page_id}_c{number}",
                            "doc_name": path.stem,
                            "page_id": page_id,
                            "text": text,
                        }
                    )
    return chunks


# --------------------------------------------------------------
# Part 3: The best score text search could possibly get
# --------------------------------------------------------------


def show_ceiling(chunks):
    """If a gold page has no chunks, no text search can ever find it."""
    pages_with_text = {(chunk["doc_name"], chunk["page_id"]) for chunk in chunks}
    hits, recalls = [], []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        gold_pages = {
            (question["doc_name"], quote["page_id"])
            for quote in question["text_quotes"] + question["img_quotes"]
            if quote["quote_id"] in question["gold_quotes"]
        }
        if not gold_pages:
            continue
        findable = gold_pages & pages_with_text
        hits.append(bool(findable))
        recalls.append(len(findable) / len(gold_pages))
    print(f"\nBest possible score for text search, on {len(hits)} questions")
    print(f"  at least one gold page has text: {sum(hits)} questions ({sum(hits) / len(hits):.1%})")
    print(f"  share of gold pages with text:   {sum(recalls) / len(recalls):.1%}")


if __name__ == "__main__":
    chunks = build_chunks()
    CHUNKS.write_text(
        "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8"
    )

    lengths = [len(chunk["text"].split()) for chunk in chunks]
    print("Chunks:         ", len(chunks))
    print("Pages with text:", len({(chunk["doc_name"], chunk["page_id"]) for chunk in chunks}))
    print("Words per chunk: median", round(statistics.median(lengths)), "| longest", max(lengths))

    # The Costco balance sheet: the gold table from the example in Step 2.
    example = next(c for c in chunks if c["doc_name"] == "COSTCO_2021_10K" and c["page_id"] == 37)
    print(f"\n--- {example['chunk_id']} ---\n{example['text'][:600]}...")

    show_ceiling(chunks)
