"""Connect to Qdrant and create our collection. Every search method uses this file."""

import json
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from utils.pdf_sets import DATA_DIR, SUFFIX

CHUNKS = DATA_DIR / "chunks.jsonl"
COLLECTION = f"mmdocrag_chunks{SUFFIX}"  # one point per text chunk
PAGES_COLLECTION = f"mmdocrag_pages{SUFFIX}"  # one point per page image
COLQWEN2_COLLECTION = f"mmdocrag_pages_colqwen2{SUFFIX}"  # one point per page, with many vectors each

# One chunk can have several vectors, each with its own name.
BM25_VECTOR = "bm25"
DENSE_VECTOR = "bge_m3"  # stays empty until the next step


def get_client(fast_upload=False):
    """fast_upload sends vectors as binary data (gRPC), which is much smaller than text."""
    load_dotenv()
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=60,
        prefer_grpc=fast_upload,
    )


def load_chunks():
    with CHUNKS.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def create_collection(client):
    """Delete the old collection, if there is one, and create an empty one."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        # Modifier.IDF: Qdrant works out how rare each word is, which BM25 needs.
        sparse_vectors_config={BM25_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        vectors_config={DENSE_VECTOR: models.VectorParams(size=1024, distance=models.Distance.COSINE)},
    )
    # Needed to filter by PDF.
    client.create_payload_index(
        COLLECTION, "doc_name", models.PayloadSchemaType.KEYWORD, wait=True
    )


def only_document(doc_name):
    """A filter that searches inside one PDF."""
    return models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name))]
    )


def pdf_filter(question, inside_document):
    """Which PDFs may this question search? None means all of them.

    inside_document   only the correct PDF (we tell the search which one it is)
    only_pdfs         the PDFs that pdf_filter.py picked from the words of the question
    """
    if inside_document:
        return only_document(question["doc_name"])
    if question.get("only_pdfs"):
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_name", match=models.MatchAny(any=question["only_pdfs"])
                )
            ]
        )
    return None
