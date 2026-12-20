"""Step 12: combine text search and page-image search.

Text search is good at exact words and numbers. ColQwen2 sees the page itself, so it
also finds scanned pages. We combine their rankings in two ways:
  - plain RRF  the same formula as in hybrid.py
  - fair RRF   a page without any text can't appear in the text ranking, so we don't
               count that against it

We combine PAGES here, because ColQwen2 does not know chunks. No new model, no upload.

    uv run multimodal.py
"""

from collections import defaultdict

import colqwen2_pages
import dense
from clip_pages import evaluate_pages, list_pages
from hybrid import RRF_K
from rerank import load_scores, rerank, search_all
from utils.evaluation import chunks_to_pages, load_questions
from utils.vector_db import get_client, load_chunks


# --------------------------------------------------------------
# Part 1: Combine a text ranking and an image ranking
# --------------------------------------------------------------


def combine(text_ranking, image_ranking, pages_with_text, fair):
    """Both rankings give a page 1 / (60 + rank) points.

    Plain RRF adds the points, so a page gets more when BOTH searches find it.
    Fair RRF takes the average over the searches that were ABLE to find the page:
    two for a normal page, one for a scanned page.
    """
    points = defaultdict(float)
    for ranking in (text_ranking, image_ranking):
        for rank, page in enumerate(chunks_to_pages(ranking), start=1):
            points[page] += 1 / (RRF_K + rank)
    if fair:
        for page in points:
            points[page] /= 2 if page in pages_with_text else 1
    best_first = sorted(points, key=points.get, reverse=True)
    return [{"doc_name": doc_name, "page_id": page_id} for doc_name, page_id in best_first]


# --------------------------------------------------------------
# Part 2: Run it and score it
# --------------------------------------------------------------

if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    chunks = load_chunks()
    pages_with_text = set(chunks_to_pages(chunks))
    scores = load_scores()
    _, dense_questions = dense.load_embeddings(chunks, questions)
    _, image_questions = colqwen2_pages.load_embeddings(list_pages(), questions)

    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        text = search_all(client, questions, dense_questions, inside_document)
        reranked = [
            rerank(ranking, q["q_id"], scores)
            for ranking, q in zip(text["rrf"], questions, strict=True)
        ]
        images = colqwen2_pages.search(client, questions, image_questions, inside_document)

        # From the simplest text search to the best one
        for name, rankings in [("bm25", text["bm25"]), ("rrf", text["rrf"]), ("rerank", reranked)]:
            for fair in (False, True):
                results = [
                    combine(t, i, pages_with_text, fair)
                    for t, i in zip(rankings, images, strict=True)
                ]
                method = f"{name}_image_fair" if fair else f"{name}_image"
                evaluate_pages(method, setting, questions, results)
