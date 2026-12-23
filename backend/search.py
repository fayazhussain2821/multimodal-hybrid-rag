"""Store uploaded PDFs in Qdrant and find the best pages for a question.

This is our final search from multimodal.py: BM25 + ColQwen2 -> fair RRF. All uploads share two
collections, and a filter makes sure that a question only sees its own PDF.
"""

import uuid
from functools import lru_cache

from qdrant_client import models

from bm25 import chunk_vector, question_vector, tokenize
from prepare_chunks import split_page
from utils.fusion import combine
from utils.vector_db import get_client

CHUNKS = "live_chunks"  # one point per text chunk
PAGES = "live_pages"  # one point per page, with many vectors
BM25 = "bm25"
COLQWEN2 = "colqwen2"
LIMIT = 50
TOP_PAGES = 5


@lru_cache(maxsize=1)
def client():
    return get_client(fast_upload=True)


def create_collections():
    if not client().collection_exists(CHUNKS):
        client().create_collection(
            CHUNKS,
            vectors_config={},
            sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        client().create_payload_index(CHUNKS, "doc_name", models.PayloadSchemaType.KEYWORD)
    if not client().collection_exists(PAGES):
        client().create_collection(
            PAGES,
            vectors_config={
                COLQWEN2: models.VectorParams(
                    size=128,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),  # few pages, so compare them all
                )
            },
        )
        client().create_payload_index(PAGES, "doc_name", models.PayloadSchemaType.KEYWORD)


def only(document_id):
    """doc_name holds the random id of the upload: two visitors can upload the same file name."""
    return models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=document_id))]
    )


def point_id(document_id, place):
    """The same page always gets the same id, so storing it twice makes no copy."""
    return str(uuid.uuid5(uuid.UUID(document_id), place))


def store_text(document_id, texts):
    """Returns the numbers of the pages that have text."""
    chunks = [(page_id, chunk) for page_id, text in enumerate(texts) for chunk in split_page(text)]
    words = [tokenize(chunk) for _, chunk in chunks]
    average_length = sum(map(len, words)) / max(len(words), 1)
    points = [
        models.PointStruct(
            id=point_id(document_id, f"chunk {number}"),
            vector={BM25: chunk_vector(w, average_length)},
            payload={"doc_name": document_id, "page_id": page_id},
        )
        for number, ((page_id, _), w) in enumerate(zip(chunks, words, strict=True))
        if w
    ]
    if points:
        client().upsert(CHUNKS, points, wait=True)
    return sorted({page_id for page_id, _ in chunks})


def store_pages(document_id, page_ids, vectors):
    points = [
        models.PointStruct(
            id=point_id(document_id, f"page {page_id}"),
            vector={COLQWEN2: v.tolist()},
            payload={"doc_name": document_id, "page_id": page_id},
        )
        for page_id, v in zip(page_ids, vectors, strict=True)
    ]
    client().upsert(PAGES, points, wait=True)


def delete(document_id):
    for collection in (CHUNKS, PAGES):
        client().delete(collection, models.FilterSelector(filter=only(document_id)), wait=True)


def ranking(collection, vector, name, document_id):
    points = client().query_points(
        collection,
        query=vector,
        using=name,
        query_filter=only(document_id),
        limit=LIMIT,
        with_payload=True,
    )
    return [point.payload for point in points.points]


def find_pages(document_id, question, question_vectors, pages_with_text):
    """The numbers of the best pages, best first."""
    words = question_vector(question)
    text = ranking(CHUNKS, words, BM25, document_id) if words.indices else []
    images = ranking(PAGES, question_vectors.tolist(), COLQWEN2, document_id)
    with_text = {(document_id, page_id) for page_id in pages_with_text}
    return [page["page_id"] for page in combine(text, images, with_text, fair=True)][:TOP_PAGES]
