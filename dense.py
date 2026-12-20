"""Step 6: search by meaning with BGE-M3.

BM25 needs the same WORDS. A dense model turns text into 1024 numbers that stand
for its MEANING, so "how much did they earn" can match "net income".

The model runs on a free Colab GPU (notebooks/bge_m3_embeddings.ipynb), which
gives us one file of vectors. This script only stores and searches them.

    uv run dense.py
"""

import numpy as np
from qdrant_client import models

from utils.evaluation import chunks_to_pages, evaluate, load_questions
from utils.pdf_sets import DATA_DIR
from utils.vector_db import COLLECTION, DENSE_VECTOR, get_client, load_chunks, only_document

EMBEDDINGS = DATA_DIR / "bge_m3.npz"
BATCH = 128


# --------------------------------------------------------------
# Part 1: Load the vectors from Colab and check them
# --------------------------------------------------------------


def load_embeddings(chunks, questions):
    """A vector in the wrong row would ruin every score without any error, so check the order."""
    file = np.load(EMBEDDINGS)
    if file["chunk_ids"].tolist() != [chunk["chunk_id"] for chunk in chunks]:
        raise ValueError("These vectors belong to different chunks. Run the Colab notebook again.")
    if file["question_ids"].tolist() != [q["q_id"] for q in questions]:
        raise ValueError("These vectors belong to different questions. Run the Colab notebook again.")
    return file["chunk_vectors"].astype(np.float32), file["question_vectors"].astype(np.float32)


# --------------------------------------------------------------
# Part 2: Add a dense vector to every chunk in Qdrant
# --------------------------------------------------------------


def store_vectors(client, vectors):
    """update_vectors adds the new vector and keeps the BM25 vector that is already there."""
    for start in range(0, len(vectors), BATCH):
        client.update_vectors(
            COLLECTION,
            points=[
                models.PointVectors(id=start + i, vector={DENSE_VECTOR: vector.tolist()})
                for i, vector in enumerate(vectors[start : start + BATCH])
            ],
            wait=True,
        )


# --------------------------------------------------------------
# Part 3: Search
# --------------------------------------------------------------


def search(client, questions, question_vectors, inside_document=False, limit=50):
    """Ranked chunks for every question. Same limit as BM25, so the comparison is fair."""
    requests = [
        models.QueryRequest(
            query=vector.tolist(),
            using=DENSE_VECTOR,
            filter=only_document(q["doc_name"]) if inside_document else None,
            limit=limit,
            with_payload=["chunk_id", "doc_name", "page_id"],
        )
        for q, vector in zip(questions, question_vectors, strict=True)
    ]
    responses = client.query_batch_points(COLLECTION, requests=requests)
    return [[{**p.payload, "score": p.score} for p in response.points] for response in responses]


# --------------------------------------------------------------
# Part 4: Run it and score it
# --------------------------------------------------------------

if __name__ == "__main__":
    client = get_client()
    chunks = load_chunks()
    questions = load_questions()

    if not client.collection_exists(COLLECTION) or client.count(COLLECTION).count != len(chunks):
        raise SystemExit("The chunks are not in Qdrant yet. Run this first: uv run bm25.py")

    chunk_vectors, question_vectors = load_embeddings(chunks, questions)
    print("Chunk vectors:   ", chunk_vectors.shape)
    print("Question vectors:", question_vectors.shape)
    store_vectors(client, chunk_vectors)

    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        results = search(client, questions, question_vectors, inside_document)
        evaluate("bge_m3", setting, questions, [chunks_to_pages(chunks) for chunks in results])
