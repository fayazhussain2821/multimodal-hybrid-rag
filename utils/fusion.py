"""Combine a text ranking and an image ranking. The tests and the live backend both use this file."""

from collections import defaultdict

from utils.evaluation import chunks_to_pages

RRF_K = 60  # the usual value, from the original RRF paper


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
