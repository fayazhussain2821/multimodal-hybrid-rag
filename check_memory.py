"""Step 24: does the chat memory help the search?

"And from China?" is not a complete question. The GPU service rewrites it with the help of the
chat. We search with the short question, the rewritten question and the complete question from
the dataset, and count how often a correct page is found. The rules are in docs/memory_test.md.

    PDF_SET=new uv run check_memory.py

It needs about 2 of our 5 free GPU minutes. Every result is saved at once. If the minutes run
out, start it again the next day and it continues.
"""

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from gradio_client import Client
from huggingface_hub import get_zero_gpu_quota

import bm25
import colqwen2_pages
from backend.gpu import PATIENCE, unpack
from clip_pages import list_pages
from compare import likely_range
from utils.answer_text import split_answer
from utils.evaluation import TOP_K, chunks_to_pages, load_questions
from utils.fusion import combine
from utils.pdf_sets import PDF_SET, RESULTS_DIR
from utils.vector_db import get_client, load_chunks

PAIRS = Path("follow_ups.json")
OUTPUT = RESULTS_DIR / "memory_test.json"
ANSWERS = RESULTS_DIR / "answers_Qwen2.5-VL-3B-Instruct.json"
WAYS = {"short": "no memory", "rewritten": "memory", "complete": "complete question"}


# --------------------------------------------------------------
# Part 1: Search in all three ways
# --------------------------------------------------------------


def run(pairs, questions):
    """Fills OUTPUT, one pair at a time."""
    space = Client(
        os.environ["HF_SPACE"],
        token=os.environ["HF_TOKEN"],
        verbose=False,
        httpx_kwargs={"timeout": PATIENCE},
    )
    client = get_client()
    pages_with_text = set(chunks_to_pages(load_chunks()))
    _, vectors = colqwen2_pages.load_embeddings(list_pages(), questions)
    by_id = {q["q_id"]: (q, v) for q, v in zip(questions, vectors, strict=True)}
    answers = {
        row["q_id"]: split_answer(row["answer"])[0]
        for row in json.loads(ANSWERS.read_text(encoding="utf-8"))
        if row["setup"] == "page_images"
    }

    def find(target, text, question_vectors):
        q = {**target, "question": text}
        words = bm25.search(client, [q], True)[0]
        images = colqwen2_pages.search(client, [q], [question_vectors], True)[0]
        ranking = chunks_to_pages(combine(words, images, pages_with_text, fair=True))[:TOP_K]
        return [page in target["gold_pages"] for page in ranking]

    rows = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else []
    done = {row["q_id"] for row in rows}
    for pair in pairs:
        if pair["q_id"] in done:
            continue
        (first, _), (target, complete) = by_id[pair["after"]], by_id[pair["q_id"]]
        if first["doc_name"] != target["doc_name"]:
            raise ValueError(f"{pair} mixes two PDFs")
        row = {**pair, "found": {"complete": find(target, target["question"], complete)}, "gpu_seconds": {}}
        text = pair["follow_up"] or target["question"]
        chat = [[first["question"], answers[first["q_id"]]]]
        for way, history in [("short", []), ("rewritten", chat)]:
            if way == "short" and not pair["follow_up"]:
                continue  # a new topic is already a complete question
            result = space.predict(text, history, api_name="/embed_question")
            row[way] = result["question"]
            row["found"][way] = find(target, result["question"], unpack(result["vectors"]))
            row["gpu_seconds"][way] = result["gpu_seconds"]
        rows.append(row)
        OUTPUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\r{len(rows)} of {len(pairs)}", end="", flush=True)
    print()
    return rows


# --------------------------------------------------------------
# Part 2: Show the result
# --------------------------------------------------------------


def hits(rows, way, k):
    return np.array([any(row["found"][way][:k]) for row in rows])


def show(rows, by_id):
    follow_ups = [row for row in rows if row["follow_up"]]
    new_topics = [row for row in rows if not row["follow_up"]]

    for row in rows:
        marks = ", ".join(
            f"{name}: {'yes' if any(row['found'][way]) else 'NO'}"
            for way, name in WAYS.items()
            if way in row["found"]
        )
        print(f"\n{row['q_id']}, after: {by_id[row['after']]['question']}")
        print(f"  asked:      {row['follow_up'] or by_id[row['q_id']]['question']}")
        print(f"  understood: {row['rewritten']}")
        print(f"  top 5 has a correct page?  {marks}")

    print(f"\n{len(follow_ups)} follow-up questions{'hit@1':>12}{'hit@5':>9}")
    for way, name in WAYS.items():
        first, five = hits(follow_ups, way, 1).sum(), hits(follow_ups, way, TOP_K).sum()
        print(f"  {name:<24}{first:>9}{five:>9}")
    for k in (1, TOP_K):
        change = hits(follow_ups, "rewritten", k).astype(float) - hits(follow_ups, "short", k)
        low, high = likely_range(change)
        print(
            f"  Memory changes hit@{k} by {100 * change.mean():+.0f} points "
            f"(95% range: {100 * low:+.0f} to {100 * high:+.0f})"
        )

    same = hits(new_topics, "rewritten", TOP_K) == hits(new_topics, "complete", TOP_K)
    untouched = sum(row["rewritten"] == by_id[row["q_id"]]["question"].strip() for row in new_topics)
    print(f"\n{len(new_topics)} new topics: same result for {same.sum()}, question not changed for {untouched}")

    extra = [row["gpu_seconds"]["rewritten"] - row["gpu_seconds"]["short"] for row in follow_ups]
    print(f"Rewriting needs {np.mean(extra):.1f} extra GPU seconds")


if __name__ == "__main__":
    if PDF_SET != "new":
        raise SystemExit("Use PDF_SET=new, the follow-up questions belong to the new PDFs")
    load_dotenv()
    questions = load_questions()
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    try:
        rows = run(pairs, questions)
    except Exception as error:
        if "quota" not in str(error).lower():
            raise
        raise SystemExit(f"\nNo GPU minutes left today. Start it again tomorrow, it continues.\n{error}") from error
    show(rows, {q["q_id"]: q for q in questions})
    left = get_zero_gpu_quota(token=os.environ["HF_TOKEN"]).remaining
    print(f"GPU time left today, counted by Hugging Face: {left:.0f} s")
