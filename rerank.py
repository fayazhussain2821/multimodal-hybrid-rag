"""Step 9: rerank the best chunks with a slower, more careful model.

BGE-M3 turns the question and the chunk into vectors SEPARATELY, so it never sees
them side by side. A reranker reads both TOGETHER and gives one score for how well
they fit. It can't prepare anything in advance, so it only reads the best chunks.

The model runs on a free Colab GPU (notebooks/reranker.ipynb).

    uv run rerank.py --prepare    write the question + chunk pairs for Colab
    uv run rerank.py              use the scores from Colab
"""

import json
import sys
from pathlib import Path

import bm25
import dense
from hybrid import rrf
from utils.evaluation import chunks_to_pages, evaluate, load_questions
from utils.vector_db import get_client, load_chunks

PAIRS = Path("data/mmdocrag/rerank_pairs.jsonl")
SCORES = Path("data/mmdocrag/rerank_scores.jsonl")
DEPTH = 20  # how many chunks the reranker reads for each question


# --------------------------------------------------------------
# Part 1: Search with all three methods
# --------------------------------------------------------------


def search_all(client, questions, question_vectors, inside_document):
    """The ranked chunks of every method: {method: one ranking per question}."""
    bm25_results = bm25.search(client, questions, inside_document)
    dense_results = dense.search(client, questions, question_vectors, inside_document)
    rrf_results = [rrf(pair) for pair in zip(bm25_results, dense_results, strict=True)]
    return {"bm25": bm25_results, "bge_m3": dense_results, "rrf": rrf_results}


# --------------------------------------------------------------
# Part 2: Write the pairs that Colab has to score
# --------------------------------------------------------------


def write_pairs(all_results, questions, chunks):
    """Methods often find the same chunk, so each question + chunk pair is written only once."""
    texts = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
    count = 0
    with PAIRS.open("w", encoding="utf-8") as file:
        for i, q in enumerate(questions):
            chunk_ids = {
                chunk["chunk_id"]
                for results in all_results
                for rankings in results.values()
                for chunk in rankings[i][:DEPTH]
            }
            for chunk_id in sorted(chunk_ids):
                pair = {
                    "q_id": q["q_id"],
                    "chunk_id": chunk_id,
                    "question": q["question"],
                    "text": texts[chunk_id],
                }
                file.write(json.dumps(pair, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} pairs to {PAIRS}")
    print(f"Every question with every chunk would be {len(questions) * len(chunks)} pairs.")


# --------------------------------------------------------------
# Part 3: Put the best chunks in a new order
# --------------------------------------------------------------


def load_scores():
    with SCORES.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    return {(row["q_id"], row["chunk_id"]): row["score"] for row in rows}


def rerank(ranking, q_id, scores):
    """Sort the first DEPTH chunks by the reranker's score. The rest stay behind them."""
    best = sorted(ranking[:DEPTH], key=lambda chunk: scores[q_id, chunk["chunk_id"]], reverse=True)
    return best + ranking[DEPTH:]


# --------------------------------------------------------------
# Part 4: Run it
# --------------------------------------------------------------

if __name__ == "__main__":
    prepare = "--prepare" in sys.argv
    if not prepare and not SCORES.exists():
        raise SystemExit(f"{SCORES} is missing. Run --prepare, then the Colab notebook.")

    client = get_client()
    chunks = load_chunks()
    questions = load_questions()
    _, question_vectors = dense.load_embeddings(chunks, questions)
    all_results = {
        setting: search_all(client, questions, question_vectors, inside_document)
        for setting, inside_document in [("all_documents", False), ("inside_document", True)]
    }

    if prepare:
        write_pairs(all_results.values(), questions, chunks)
    else:
        scores = load_scores()
        for setting, results in all_results.items():
            for method, rankings in results.items():
                pages = [
                    chunks_to_pages(rerank(ranking, q["q_id"], scores))
                    for ranking, q in zip(rankings, questions, strict=True)
                ]
                evaluate(f"{method}_rerank", setting, questions, pages)
