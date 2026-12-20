"""Step 11: search page pictures with ColQwen2, a model made for documents.

CLIP squeezes a whole page into ONE vector. ColQwen2 keeps about 750 vectors per page,
one for each small area, and several per question, about one for each word piece.

MaxSim compares them: every question vector looks for its best match on the page, and
these best matches are added up. So "liabilities" can match one exact row of a table.

    uv run colqwen2_pages.py              use the pages in Qdrant, or upload them if missing
    uv run colqwen2_pages.py --rebuild    upload them again
"""

import sys

import numpy as np
from qdrant_client import models

from clip_pages import evaluate_pages, list_pages
from utils.evaluation import load_questions
from utils.pdf_sets import DATA_DIR
from utils.vector_db import COLQWEN2_COLLECTION, get_client, only_document

EMBEDDINGS = DATA_DIR / "colqwen2_pages.npz"
COLQWEN2_VECTOR = "colqwen2"
BATCH = 8  # pages or questions per request; one page is already about 750 vectors


# --------------------------------------------------------------
# Part 1: Load the vectors from Colab and check them
# --------------------------------------------------------------


def split(vectors, counts):
    """The file holds one long list of vectors. Cut it back into one part per page."""
    return np.split(vectors.astype(np.float32), np.cumsum(counts)[:-1])


def load_embeddings(pages, questions):
    file = np.load(EMBEDDINGS)
    if file["page_ids"].tolist() != [f"{p['doc_name']}_p{p['page_id']}" for p in pages]:
        raise ValueError("These vectors belong to different pages. Run the Colab notebook again.")
    if file["question_ids"].tolist() != [q["q_id"] for q in questions]:
        raise ValueError("These vectors belong to different questions. Run the Colab notebook again.")
    return (
        split(file["page_vectors"], file["page_counts"]),
        split(file["question_vectors"], file["question_counts"]),
    )


# --------------------------------------------------------------
# Part 2: Store one point per page, with all its vectors
# --------------------------------------------------------------


def build_index(client, pages, page_vectors):
    if client.collection_exists(COLQWEN2_COLLECTION):
        client.delete_collection(COLQWEN2_COLLECTION)
    client.create_collection(
        COLQWEN2_COLLECTION,
        vectors_config={
            COLQWEN2_VECTOR: models.VectorParams(
                size=page_vectors[0].shape[1],
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                # m=0 turns the HNSW search index off. With a few hundred pages we can compare them all.
                hnsw_config=models.HnswConfigDiff(m=0),
            )
        },
    )
    client.create_payload_index(
        COLQWEN2_COLLECTION, "doc_name", models.PayloadSchemaType.KEYWORD, wait=True
    )
    for start in range(0, len(pages), BATCH):
        client.upsert(
            COLQWEN2_COLLECTION,
            points=[
                models.PointStruct(
                    id=i, vector={COLQWEN2_VECTOR: page_vectors[i].tolist()}, payload=pages[i]
                )
                for i in range(start, min(start + BATCH, len(pages)))
            ],
            wait=True,
        )
        print(f"\r  {min(start + BATCH, len(pages))} of {len(pages)} pages", end="", flush=True)
    print()


# --------------------------------------------------------------
# Part 3: Search
# --------------------------------------------------------------


def search(client, questions, question_vectors, inside_document=False, limit=50):
    """Ranked pages for every question."""
    requests = [
        models.QueryRequest(
            query=vectors.tolist(),
            using=COLQWEN2_VECTOR,
            filter=only_document(q["doc_name"]) if inside_document else None,
            limit=limit,
            with_payload=True,
        )
        for q, vectors in zip(questions, question_vectors, strict=True)
    ]
    results = []
    for start in range(0, len(requests), BATCH):
        responses = client.query_batch_points(
            COLQWEN2_COLLECTION, requests=requests[start : start + BATCH]
        )
        results += [[{**p.payload, "score": p.score} for p in r.points] for r in responses]
    return results


# --------------------------------------------------------------
# Part 4: Run it and score it
# --------------------------------------------------------------

if __name__ == "__main__":
    client = get_client(fast_upload=True)
    questions = load_questions()
    pages = list_pages()
    page_vectors, question_vectors = load_embeddings(pages, questions)
    print(f"{len(pages)} pages with {sum(map(len, page_vectors))} vectors")

    ready = (
        client.collection_exists(COLQWEN2_COLLECTION)
        and client.count(COLQWEN2_COLLECTION).count == len(pages)
    )
    if "--rebuild" in sys.argv or not ready:
        print("Uploading the pages to Qdrant...")
        build_index(client, pages, page_vectors)

    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        results = search(client, questions, question_vectors, inside_document)
        evaluate_pages("colqwen2", setting, questions, results)
