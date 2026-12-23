"""Step 21: a fairer text baseline. Read the scanned pages with OCR.

Our text search could not read pages without text. OCR can: it finds letters in a picture
and turns them into text. Now we can ask two fair questions:
  1. search   does BM25 with OCR find the scanned pages, or do we need ColQwen2?
  2. answers  is OCR text enough for the answer model, or does it need the picture?

OCR and the answer model run on a free GPU (notebooks/ocr.ipynb).

    uv run ocr.py --prepare    write the two input files for the notebook
    uv run ocr.py              use the output of the notebook

The rules and what we expect are in docs/ocr_test.md.
"""

import json
import sys

import numpy as np
import pymupdf
from qdrant_client import models

import bm25
import colqwen2_pages
from answers import SETUPS, check
from clip_pages import evaluate_pages, list_pages
from compare import likely_range
from prepare_chunks import MIN_PAGE_WORDS, split_page
from utils.evaluation import chunks_to_pages, load_questions
from utils.fusion import combine
from utils.pdf_sets import DATA_DIR, PDF_DIR, RESULTS_DIR, SCANNED_PDFS, SUFFIX
from utils.vector_db import BM25_VECTOR, get_client, load_chunks

OCR_COLLECTION = f"mmdocrag_chunks_ocr{SUFFIX}"  # our normal collection stays as it is
INPUT_JSON = DATA_DIR / f"ocr_input{SUFFIX}.json"
INPUT_PDF = DATA_DIR / f"ocr_input{SUFFIX}.pdf"
OUTPUT = DATA_DIR / f"ocr_output{SUFFIX}.json"
ANSWERS = RESULTS_DIR / "answers_Qwen2.5-VL-3B-Instruct.json"
LIMIT = 50


# --------------------------------------------------------------
# Part 1: Write the input for the notebook
# --------------------------------------------------------------


def prepare():
    """A small PDF with only the pages without text, and the questions that saw such a page."""
    texts, without_text = {}, []
    small_pdf = pymupdf.open()
    for path in sorted(PDF_DIR.glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            for page_id, page in enumerate(pdf):
                words = page.get_text().split()
                if len(words) >= MIN_PAGE_WORDS:
                    texts[path.stem, page_id] = " ".join(words)
                else:
                    without_text.append((path.stem, page_id))
                    small_pdf.insert_pdf(pdf, from_page=page_id, to_page=page_id)
    small_pdf.save(INPUT_PDF, garbage=4, deflate=True)

    search = json.loads((RESULTS_DIR / "bm25_image_fair_all_documents.json").read_text(encoding="utf-8"))
    questions = []
    for q in search["questions"]:
        pages = [tuple(page) for page in q["found_pages"]]
        if set(pages) & set(without_text):
            questions.append(
                {
                    "q_id": q["q_id"],
                    "question": q["question"],
                    # None: this page has no text, the notebook uses the OCR text
                    "pages": [{"page": page, "text": texts.get(page)} for page in pages],
                }
            )
    data = {"pages_in_pdf": without_text, "questions": questions}
    INPUT_JSON.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{len(without_text)} pages without text, {len(questions)} questions")
    print("Saved:", INPUT_PDF)
    print("Saved:", INPUT_JSON)


# --------------------------------------------------------------
# Part 2: Search with OCR text
# --------------------------------------------------------------


def build_index(client, chunks):
    words = [bm25.tokenize(chunk["text"]) for chunk in chunks]
    average_length = sum(len(w) for w in words) / len(words)
    if client.collection_exists(OCR_COLLECTION):
        client.delete_collection(OCR_COLLECTION)
    client.create_collection(
        OCR_COLLECTION,
        vectors_config={},
        sparse_vectors_config={
            BM25_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    client.upload_points(
        OCR_COLLECTION,
        points=[
            models.PointStruct(
                id=i,
                vector={BM25_VECTOR: bm25.chunk_vector(w, average_length)},
                payload={"doc_name": chunk["doc_name"], "page_id": chunk["page_id"]},
            )
            for i, (chunk, w) in enumerate(zip(chunks, words, strict=True))
        ],
        wait=True,
    )


def search_text(client, questions):
    """The same as bm25.search, but in the collection with OCR text."""
    requests = [
        models.QueryRequest(
            query=bm25.question_vector(q["question"]), using=BM25_VECTOR, limit=LIMIT, with_payload=True
        )
        for q in questions
    ]
    responses = client.query_batch_points(OCR_COLLECTION, requests=requests)
    return [[p.payload for p in response.points] for response in responses]


def test_search(ocr_pages):
    client = get_client()
    questions = load_questions()
    chunks = load_chunks()
    ocr_chunks = [
        {"doc_name": page["page"][0], "page_id": page["page"][1], "text": text}
        for page in ocr_pages
        for text in split_page(page["text"])
    ]
    print(f"{len(chunks)} normal chunks + {len(ocr_chunks)} chunks from OCR")
    build_index(client, chunks + ocr_chunks)

    text = search_text(client, questions)
    evaluate_pages("bm25_ocr", "all_documents", questions, text)

    _, image_questions = colqwen2_pages.load_embeddings(list_pages(), questions)
    images = colqwen2_pages.search(client, questions, image_questions)
    pages_with_text = set(chunks_to_pages(chunks + ocr_chunks))
    both = [combine(t, i, pages_with_text, fair=True) for t, i in zip(text, images, strict=True)]
    evaluate_pages("bm25_ocr_image", "all_documents", questions, both)


# --------------------------------------------------------------
# Part 3: Answers with OCR text
# --------------------------------------------------------------


def test_answers(new_answers):
    """Questions without a scanned page keep their old answer, because their input is the same."""
    questions = {q["q_id"]: q for q in load_questions()}
    old = {(r["q_id"], r["setup"]): r for r in json.loads(ANSWERS.read_text(encoding="utf-8"))}
    new = {(r["q_id"], r["setup"]): r for r in new_answers}

    repeated = [q_id for q_id, setup in new if setup == "page_text"]
    same = sum(new[q_id, "page_text"]["answer"] == old[q_id, "page_text"]["answer"] for q_id in repeated)
    print(f"\nControl: {same} of {len(repeated)} repeated page_text answers are the same as before")

    rows = []
    for q_id, q in questions.items():
        text = old[q_id, "page_text"]
        row = {**text, **new.get((q_id, "page_text_ocr"), {}), "setup": "page_text"}
        row["checks"] = check(row, q, text["correct_answer"])
        rows.append({**row, "setup": "page_text_ocr"})
    path = RESULTS_DIR / "answers_ocr.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    scores = {(r["q_id"], r["setup"]): r["checks"]["numbers"] for r in [*old.values(), *rows]}
    q_ids = [q_id for q_id in questions if scores[q_id, "page_text_ocr"] is not None]
    values = {s: np.array([scores[i, s] for i in q_ids]) for s in [*SETUPS, "page_text_ocr"]}
    scanned = np.array([questions[i]["doc_name"] in SCANNED_PDFS for i in q_ids])
    groups = {"all": scanned | True, "readable": ~scanned, "scanned": scanned}

    print("\n  Numbers score" + "".join(f"{f'{name} ({g.sum()})':>16}" for name, g in groups.items()))
    for setup in ("page_text", "page_text_ocr", "page_images"):
        print(f"  {setup:<13}" + "".join(f"{values[setup][g].mean():>16.1%}" for g in groups.values()))
    print("\n  Change in the numbers score, with its 95% range")
    for a, b in [("page_text", "page_text_ocr"), ("page_text_ocr", "page_images")]:
        for name in ("all", "scanned"):
            change = (values[b] - values[a])[groups[name]]
            low, high = likely_range(change)
            verdict = "could be luck" if low <= 0 <= high else "clear difference"
            print(
                f"  {a + ' -> ' + b:<32}{name:<10}{100 * change.mean():>+6.1f}"
                f"   {100 * low:+.1f} to {100 * high:+.1f}  ({verdict})"
            )


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    elif not OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} is missing. Run notebooks/ocr.ipynb first.")
    else:
        output = json.loads(OUTPUT.read_text(encoding="utf-8"))
        test_search(output["pages"])
        test_answers(output["answers"])
