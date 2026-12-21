"""Step 18: how fast is Qdrant, and what do we lose when we make it faster?

Exact search compares the question with EVERY vector. It is always right, but it gets
slower when the collection grows. HNSW is a map between similar vectors. The search jumps
from neighbour to neighbour and looks at only a few vectors, so it can miss some.

hnsw_ef says how many candidates HNSW keeps while it searches: more = better but slower.

Our text collection is too small to show this. So we also use the ColQwen2 vectors: each
one stands for a small area of a page. A test collection gets 10,000, then 50,000, then
150,000 of them, and is deleted at the end. Our real collections are only read.

    uv run qdrant_speed.py
"""

import json
import time

import numpy as np
from qdrant_client import models

from colqwen2_pages import EMBEDDINGS as COLQWEN2_FILE
from dense import load_embeddings
from utils.evaluation import load_questions
from utils.pdf_sets import RESULTS_DIR
from utils.vector_db import COLLECTION, DENSE_VECTOR, get_client, load_chunks

TEST_COLLECTION = "mmdocrag_speed_test"
SIZES = [10_000, 50_000, 150_000]
QUERIES = 200
TOP = 10
EF_VALUES = [16, 64, 128, 256]
MAX_WAIT = 20 * 60  # seconds to wait for the HNSW index


# --------------------------------------------------------------
# Part 1: Measure one collection
# --------------------------------------------------------------


def timed_search(client, collection, vector, params, using=None):
    """Returns the scores, Qdrant's own time and the total time with internet, both in ms."""
    request = models.QueryRequest(
        query=vector.tolist(), using=using, params=params, limit=TOP, with_payload=False
    )
    start = time.perf_counter()
    # The normal client.query_points hides Qdrant's own time, so we call the API below it.
    reply = client.http.search_api.query_points(collection_name=collection, query_request=request)
    total = time.perf_counter() - start
    return [point.score for point in reply.result.points], reply.time * 1000, total * 1000


def found_share(scores, exact_scores):
    """Recall@10: how many of the true top 10 did we find?

    We compare scores, not ids: when two vectors are equally good, both are right.
    """
    worst_allowed = exact_scores[-1] - 1e-5
    return sum(score >= worst_allowed for score in scores) / len(exact_scores)


def measure(client, collection, query_vectors, settings, using=None):
    """Every query runs with every setting in turn, so a slow moment hits all settings alike."""
    for vector in query_vectors[:10]:  # the first searches are slow, so we don't count them
        for params in settings.values():
            timed_search(client, collection, vector, params, using)

    rows = {name: [] for name in settings}
    for vector in query_vectors:
        replies = {
            name: timed_search(client, collection, vector, params, using)
            for name, params in settings.items()
        }
        for name, (scores, qdrant_ms, total_ms) in replies.items():
            rows[name].append((found_share(scores, replies["exact"][0]), qdrant_ms, total_ms))

    report = {}
    print(f"  {'search':<12}{'recall@10':>11}{'median ms':>11}{'95% below':>11}{'with internet':>15}")
    for name, values in rows.items():
        recall, qdrant_ms, total_ms = np.array(values).T
        report[name] = {
            "recall@10": float(recall.mean()),
            "median_ms": float(np.median(qdrant_ms)),
            "p95_ms": float(np.percentile(qdrant_ms, 95)),
            "median_total_ms": float(np.median(total_ms)),
        }
        r = report[name]
        print(
            f"  {name:<12}{r['recall@10']:>11.1%}{r['median_ms']:>11.2f}"
            f"{r['p95_ms']:>11.2f}{r['median_total_ms']:>15.1f}"
        )
    return report


# --------------------------------------------------------------
# Part 2: The test collection
# --------------------------------------------------------------


def build_test_collection(client, vectors):
    """Upload first and build the index afterwards, so we can time each part on its own."""
    if client.collection_exists(TEST_COLLECTION):
        client.delete_collection(TEST_COLLECTION)
    client.create_collection(
        TEST_COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        # Normally Qdrant ignores HNSW for small data. A low limit lets us test it anyway.
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, full_scan_threshold=10),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),  # 0 = no index yet
    )
    start = time.time()
    client.upload_collection(
        TEST_COLLECTION, vectors=vectors, ids=range(len(vectors)), batch_size=1000, wait=True
    )
    upload_seconds = time.time() - start

    start = time.time()
    client.update_collection(
        TEST_COLLECTION, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=100)
    )
    while True:
        info = client.get_collection(TEST_COLLECTION)
        indexed = info.indexed_vectors_count or 0
        # A few new vectors may stay outside the index, that is normal
        if info.status == models.CollectionStatus.GREEN and indexed >= 0.99 * len(vectors):
            break
        if time.time() - start > MAX_WAIT:
            raise SystemExit(f"\nThe index is not ready: {indexed} of {len(vectors)}, {info.status}")
        print(f"\r  building the index: {indexed} of {len(vectors)}   ", end="", flush=True)
        time.sleep(1)
    index_seconds = time.time() - start
    print(f"\r  upload {upload_seconds:.0f} s, HNSW index {index_seconds:.0f} s" + " " * 20)
    return {"upload_seconds": upload_seconds, "index_seconds": index_seconds, "indexed": indexed}


# --------------------------------------------------------------
# Part 3: Run it
# --------------------------------------------------------------


def main():
    client = get_client(fast_upload=True)
    exact = models.SearchParams(exact=True)
    report = {"queries": QUERIES, "top": TOP}

    # Our real text collection, with its normal settings
    _, question_vectors = load_embeddings(load_chunks(), load_questions())
    info = client.get_collection(COLLECTION)
    print(f"\n=== Our text chunks: {info.points_count} vectors with 1,024 numbers each ===")
    print("  vectors in an HNSW index:", info.indexed_vectors_count or 0)
    settings = {"exact": exact, "normal": models.SearchParams()}
    report["text_chunks"] = {
        "vectors": info.points_count,
        "indexed": info.indexed_vectors_count or 0,
        "searches": measure(client, COLLECTION, question_vectors, settings, DENSE_VECTOR),
    }

    # Page areas from ColQwen2, and word pieces from the questions to search with
    file = np.load(COLQWEN2_FILE)
    rng = np.random.default_rng(0)  # always the same random choice
    areas = file["page_vectors"]
    areas = areas[rng.permutation(len(areas))[: max(SIZES)]].astype(np.float32)
    words = np.unique(file["question_vectors"], axis=0)
    words = words[rng.permutation(len(words))[:QUERIES]].astype(np.float32)

    settings = {"exact": exact} | {
        f"hnsw {ef}": models.SearchParams(hnsw_ef=ef) for ef in EF_VALUES
    }
    report["page_areas"] = []
    try:
        for size in SIZES:
            print(f"\n=== Page areas: {size:,} vectors with 128 numbers each ===")
            build = build_test_collection(client, areas[:size])
            searches = measure(client, TEST_COLLECTION, words, settings)
            report["page_areas"].append({"vectors": size, **build, "searches": searches})
    finally:
        client.delete_collection(TEST_COLLECTION)
        print("\nTest collection deleted.")

    path = RESULTS_DIR / "qdrant_speed.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", path)
    print("\n  recall@10       share of the true 10 best vectors that the search found")
    print("  median ms       Qdrant's own time for a typical search")
    print("  95% below       95 of 100 searches were faster than this")
    print("  with internet   the same search, measured on this laptop")


if __name__ == "__main__":
    main()
