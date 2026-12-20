"""Step 8: hybrid search. Combine the BM25 ranking and the BGE-M3 ranking.

We try two ways to combine them:
  - add_scores  add the two scores. Simple, but BM25 scores are much bigger numbers.
  - rrf         Reciprocal Rank Fusion: ignore the scores and use only the positions.

Nothing new is stored in Qdrant. We only combine two searches we already have.

    uv run hybrid.py
"""

from collections import defaultdict

import bm25
import dense
from utils.evaluation import chunks_to_pages, evaluate, load_questions
from utils.vector_db import get_client, load_chunks

RRF_K = 60  # the usual value, from the original RRF paper


# --------------------------------------------------------------
# Part 1: Two ways to combine two rankings
# --------------------------------------------------------------


def combine(rankings, points_for):
    """Give every chunk points from each ranking, add them up, and sort."""
    total = defaultdict(float)
    chunks = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            total[chunk["chunk_id"]] += points_for(rank, chunk)
            chunks[chunk["chunk_id"]] = chunk
    best_first = sorted(total, key=total.get, reverse=True)
    return [{**chunks[chunk_id], "score": total[chunk_id]} for chunk_id in best_first]


def add_scores(rankings):
    return combine(rankings, lambda rank, chunk: chunk["score"])


def rrf(rankings):
    """Rank 1 gives 1/61 points, rank 2 gives 1/62, and so on.

    A chunk that both methods rank well beats a chunk that only one method likes.
    """
    return combine(rankings, lambda rank, chunk: 1 / (RRF_K + rank))


# --------------------------------------------------------------
# Part 2: Run it and score it
# --------------------------------------------------------------

if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    _, question_vectors = dense.load_embeddings(load_chunks(), questions)

    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        bm25_results = bm25.search(client, questions, inside_document)
        dense_results = dense.search(client, questions, question_vectors, inside_document)
        pairs = list(zip(bm25_results, dense_results, strict=True))

        for method, fuse in [("add_scores", add_scores), ("rrf", rrf)]:
            evaluate(method, setting, questions, [chunks_to_pages(fuse(pair)) for pair in pairs])
