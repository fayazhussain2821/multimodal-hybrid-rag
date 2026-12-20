"""Step 5: keyword search with BM25, stored in Qdrant, with our first real score.

BM25 gives a chunk a high score when it contains the words of the question:
  - a rare word ("goodwill") counts more than a common one ("company")  -> IDF
  - repeating a word helps, but less and less each time                 -> K1
  - long chunks get no advantage just for having more words             -> B

We turn each chunk into a SPARSE vector: {word: weight}. There are thousands of
possible words, but a chunk stores only the words it contains.

    uv run bm25.py              use the index in Qdrant, or create it if it is missing
    uv run bm25.py --rebuild    delete the index and create it again
"""

import re
import sys
import zlib
from collections import Counter

from qdrant_client import models

from utils.evaluation import chunks_to_pages, evaluate, load_questions
from utils.vector_db import (
    BM25_VECTOR,
    COLLECTION,
    create_collection,
    get_client,
    load_chunks,
    only_document,
)

K1 = 1.2  # the usual starting values for BM25
B = 0.75

# Words that appear in almost every question and say nothing about the topic.
STOPWORDS = set(
    "a an and are as at be been by did do does for from had has have how in into is it its of on "
    "or that the their these this those to was were what when where which who why will with".split()
)


# --------------------------------------------------------------
# Part 1: Text -> words -> sparse vector
# --------------------------------------------------------------


def tokenize(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # 11,258 -> 11258
    return [word for word in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text) if word not in STOPWORDS]


def word_id(word):
    """Qdrant wants numbers, not words. The same word always gets the same number."""
    return zlib.crc32(word.encode())


def chunk_vector(words, average_length):
    length_penalty = K1 * (1 - B + B * len(words) / average_length)
    weights = {
        word_id(word): count * (K1 + 1) / (count + length_penalty)
        for word, count in Counter(words).items()
    }
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def question_vector(text):
    ids = {word_id(word) for word in tokenize(text)}
    return models.SparseVector(indices=list(ids), values=[1.0] * len(ids))


# --------------------------------------------------------------
# Part 2: Store every chunk in Qdrant
# --------------------------------------------------------------


def build_index(client, chunks):
    words = [tokenize(chunk["text"]) for chunk in chunks]
    average_length = sum(len(w) for w in words) / len(words)
    create_collection(client)
    client.upload_points(
        COLLECTION,
        points=[
            models.PointStruct(
                id=i, vector={BM25_VECTOR: chunk_vector(w, average_length)}, payload=chunk
            )
            for i, (chunk, w) in enumerate(zip(chunks, words, strict=True))
        ],
        wait=True,
    )


# --------------------------------------------------------------
# Part 3: Search
# --------------------------------------------------------------


def search(client, questions, inside_document=False, limit=50):
    """Ranked chunks for every question. We ask for 50, because one page can have several chunks."""
    requests = [
        models.QueryRequest(
            query=question_vector(q["question"]),
            using=BM25_VECTOR,
            filter=only_document(q["doc_name"]) if inside_document else None,
            limit=limit,
            with_payload=["chunk_id", "doc_name", "page_id"],
        )
        for q in questions
    ]
    responses = client.query_batch_points(COLLECTION, requests=requests)
    return [[{**p.payload, "score": p.score} for p in response.points] for response in responses]


# --------------------------------------------------------------
# Part 4: Run it and score it
# --------------------------------------------------------------

if __name__ == "__main__":
    client = get_client()
    chunks = load_chunks()

    ready = client.collection_exists(COLLECTION) and client.count(COLLECTION).count == len(chunks)
    if "--rebuild" in sys.argv or not ready:
        print(f"Uploading {len(chunks)} chunks to Qdrant...")
        build_index(client, chunks)
    print("Chunks in Qdrant:", client.count(COLLECTION).count)

    questions = load_questions()
    for setting, inside_document in [("all_documents", False), ("inside_document", True)]:
        results = search(client, questions, inside_document)
        evaluate("bm25", setting, questions, [chunks_to_pages(chunks) for chunks in results])
