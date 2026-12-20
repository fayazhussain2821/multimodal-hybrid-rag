"""Step 10: search pictures of the pages with CLIP, without reading any text.

CLIP was trained on photos with captions. It turns a picture and a text into vectors
in the same space, so a question can be compared with a page image directly.

The model runs on a free Colab GPU (notebooks/clip_pages.ipynb). The pages get their
own collection in Qdrant, because here one point is a page and not a text chunk.

    uv run clip_pages.py
"""

from pathlib import Path

import numpy as np
import pymupdf
from qdrant_client import models

from utils.evaluation import chunks_to_pages, evaluate, load_questions
from utils.vector_db import PAGES_COLLECTION, get_client, only_document

EMBEDDINGS = Path("data/mmdocrag/clip_pages.npz")
PDF_DIR = Path("data/mmdocrag/pdfs")
CLIP_VECTOR = "clip"
SCANNED_PDF = "finalmediafindingspdf-141228031149-conversion-gate02_95"


# --------------------------------------------------------------
# Part 1: Load the vectors from Colab and check them
# --------------------------------------------------------------


def list_pages():
    """Every page of every PDF, in the same order as in the notebook."""
    pages = []
    for path in sorted(PDF_DIR.glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            pages += [{"doc_name": path.stem, "page_id": page_id} for page_id in range(len(pdf))]
    return pages


def load_embeddings(pages, questions):
    """A vector in the wrong row would ruin every score without any error, so check the order."""
    file = np.load(EMBEDDINGS)
    if file["page_ids"].tolist() != [f"{p['doc_name']}_p{p['page_id']}" for p in pages]:
        raise ValueError("These vectors belong to different pages. Run the Colab notebook again.")
    if file["question_ids"].tolist() != [q["q_id"] for q in questions]:
        raise ValueError("These vectors belong to different questions. Run the Colab notebook again.")
    return file["page_vectors"].astype(np.float32), file["question_vectors"].astype(np.float32)


# --------------------------------------------------------------
# Part 2: Store one point per page in Qdrant
# --------------------------------------------------------------


def build_index(client, pages, vectors):
    if client.collection_exists(PAGES_COLLECTION):
        client.delete_collection(PAGES_COLLECTION)
    client.create_collection(
        PAGES_COLLECTION,
        vectors_config={
            CLIP_VECTOR: models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            )
        },
    )
    client.create_payload_index(
        PAGES_COLLECTION, "doc_name", models.PayloadSchemaType.KEYWORD, wait=True
    )
    client.upload_points(
        PAGES_COLLECTION,
        points=[
            models.PointStruct(id=i, vector={CLIP_VECTOR: vector.tolist()}, payload=page)
            for i, (page, vector) in enumerate(zip(pages, vectors, strict=True))
        ],
        wait=True,
    )


# --------------------------------------------------------------
# Part 3: Search
# --------------------------------------------------------------


def search(client, questions, question_vectors, inside_document=False, limit=50):
    """Ranked pages for every question."""
    requests = [
        models.QueryRequest(
            query=vector.tolist(),
            using=CLIP_VECTOR,
            filter=only_document(q["doc_name"]) if inside_document else None,
            limit=limit,
            with_payload=True,
        )
        for q, vector in zip(questions, question_vectors, strict=True)
    ]
    responses = client.query_batch_points(PAGES_COLLECTION, requests=requests)
    return [[{**p.payload, "score": p.score} for p in response.points] for response in responses]


# --------------------------------------------------------------
# Part 4: Run it and score it
# --------------------------------------------------------------


def evaluate_pages(method, setting, questions, results):
    """The normal scores, plus the PDF that no text search can read."""
    scores = evaluate(method, setting, questions, [chunks_to_pages(r) for r in results])
    scanned = [s["hit@5"] for q, s in zip(questions, scores) if q["doc_name"] == SCANNED_PDF]
    print(f"  Scanned PDF: correct page in the top 5 for {sum(scanned):.0f} of {len(scanned)}")


if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    pages = list_pages()
    page_vectors, question_vectors = load_embeddings(pages, questions)
    build_index(client, pages, page_vectors)
    print("Pages in Qdrant:", client.count(PAGES_COLLECTION).count)

    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        results = search(client, questions, question_vectors, inside_document)
        evaluate_pages("clip", setting, questions, results)
