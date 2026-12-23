"""Step 22: does the GPU service give the same results as our tests, and how much GPU time does it need?

The models moved from a notebook to Hugging Face ZeroGPU, with another GPU and newer versions.
So we send it pages and questions we already know, and compare with the saved results.

    PDF_SET=new uv run check_space.py            5 questions
    PDF_SET=new uv run check_space.py 10         10 questions

.env needs HF_SPACE (like name/multimodal-rag-gpu) and HF_TOKEN.
"""

import base64
import io
import json
import os
import sys
import time

import numpy as np
import pymupdf
from dotenv import load_dotenv
from gradio_client import Client
from huggingface_hub import get_zero_gpu_quota
from PIL import Image

import bm25
import colqwen2_pages
from answers import load_answer_key, number_score
from clip_pages import list_pages
from utils.evaluation import chunks_to_pages, load_questions
from utils.fusion import combine
from utils.pdf_sets import PDF_DIR, RESULTS_DIR
from utils.vector_db import get_client, load_chunks

ANSWERS = RESULTS_DIR / "answers_Qwen2.5-VL-3B-Instruct.json"
ANSWER_PIXELS = 1_000_000  # as in answers.ipynb
PATIENCE = 120  # seconds; a Space that just started needs a while for its first reply


# --------------------------------------------------------------
# Part 1: Pages as pictures, and vectors as text
# --------------------------------------------------------------


def page_picture(doc_name, page_id, for_answer):
    """The two models saw pages in different sizes in our tests, so we keep that."""
    with pymupdf.open(PDF_DIR / f"{doc_name}.pdf") as pdf:
        page = pdf[page_id]
        zoom = (ANSWER_PIXELS / (page.rect.width * page.rect.height)) ** 0.5 if for_answer else 100 / 72
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
    file = io.BytesIO()
    Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples).save(file, "PNG")
    return base64.b64encode(file.getvalue()).decode()


def unpack(text):
    return np.frombuffer(base64.b64decode(text), np.float16).reshape(-1, 128).astype(np.float32)


def similarity(new, old):
    """1.0 means the same vectors. Compares each vector with its old version."""
    if new.shape != old.shape:
        return 0.0
    lengths = np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1)
    return float(((new * old).sum(axis=1) / lengths).mean())


# --------------------------------------------------------------
# Part 2: Compare the service with the saved results
# --------------------------------------------------------------


def call(space, name, *inputs):
    start = time.time()
    result = space.predict(*inputs, api_name=f"/{name}")
    return result, result["gpu_seconds"], time.time() - start


def quota_left():
    """The GPU seconds we still have today, as Hugging Face counts them."""
    return get_zero_gpu_quota(token=os.environ["HF_TOKEN"]).remaining


def check_pages(space, pages, page_vectors):
    chosen = [0, len(pages) // 3, 2 * len(pages) // 3, len(pages) - 1]
    pictures = [page_picture(pages[i]["doc_name"], pages[i]["page_id"], False) for i in chosen]
    result, gpu, total = call(space, "embed_pages", pictures)
    same = [similarity(unpack(v), page_vectors[i]) for v, i in zip(result["vectors"], chosen, strict=True)]
    print(f"4 pages: similarity {min(same):.3f} or higher, {gpu:.1f} s GPU, {total:.1f} s in total")
    return gpu / len(chosen)


def main(how_many):
    load_dotenv()
    space = Client(
        os.environ["HF_SPACE"],
        token=os.environ["HF_TOKEN"],
        verbose=False,
        httpx_kwargs={"timeout": PATIENCE},
    )
    client = get_client()
    questions, key = load_questions(), load_answer_key()
    pages = list_pages()
    page_vectors, question_vectors = colqwen2_pages.load_embeddings(pages, questions)
    pages_with_text = set(chunks_to_pages(load_chunks()))
    saved = {
        (row["q_id"], row["setup"]): row for row in json.loads(ANSWERS.read_text(encoding="utf-8"))
    }
    quota_start = quota_left()
    page_seconds = check_pages(space, pages, page_vectors)
    quota_pages = quota_left()

    # Questions with numbers to check, spread over the whole list. The service cuts spaces at the
    # start and end of a question. Two questions have such a space, so their vectors can't match.
    usable = [
        i
        for i, q in enumerate(questions)
        if saved[q["q_id"], "page_images"]["checks"]["numbers"] is not None
        and q["question"] == q["question"].strip()
    ]
    chosen = [usable[i] for i in np.linspace(0, len(usable) - 1, how_many).astype(int)]
    gpu_times, totals, same_order, same_pages, new_scores, old_scores = [], [], 0, 0, [], []
    for i in chosen:
        q, old = questions[i], saved[questions[i]["q_id"], "page_images"]
        result, gpu_1, total_1 = call(space, "embed_question", q["question"], [])
        vectors = unpack(result["vectors"])
        text = bm25.search(client, [q], False)[0]
        images = colqwen2_pages.search(client, [q], [vectors])[0]
        found = chunks_to_pages(combine(text, images, pages_with_text, fair=True))[:5]
        expected = [tuple(page) for page in old["pages"]]
        same_order += found == expected
        same_pages += set(found) == set(expected)

        # The saved pages, so that a different answer can only come from the model
        pictures = [page_picture(*page, True) for page in old["pages"]]
        names = [doc_name for doc_name, _ in old["pages"]]
        result, gpu_2, total_2 = call(space, "answer", q["question"], pictures, names)
        score = number_score(result["answer"], key[q["q_id"]], q["question"])
        new_scores.append(score)
        old_scores.append(old["checks"]["numbers"])
        gpu_times.append(gpu_1 + gpu_2)
        totals.append(total_1 + total_2)
        print(f"\n{q['q_id']}: {q['question']}")
        print(f"  question vectors: similarity {similarity(vectors, question_vectors[i]):.3f}")
        print(f"  saved answer ({old_scores[-1]:.2f}): {' '.join(old['answer'].split())[:150]}")
        print(f"  new answer   ({score:.2f}): {' '.join(result['answer'].split())[:150]}")
        print(f"  GPU {gpu_1:.1f} + {gpu_2:.1f} s, in total {totals[-1]:.1f} s")

    seconds = np.mean(gpu_times)
    print(f"\nSame top 5 pages:  {same_pages} of {len(chosen)}, in the same order {same_order}")
    print(f"Numbers score:     saved {np.mean(old_scores):.2f}, new {np.mean(new_scores):.2f}")
    print(f"GPU per question:  {seconds:.1f} s, waiting time {np.mean(totals):.1f} s")
    print(f"A new PDF with 20 pages needs about {20 * page_seconds:.0f} s GPU")
    quota_end = quota_left()
    print(f"\nGPU time today, counted by Hugging Face: {quota_start:.0f} s before, {quota_end:.0f} s now")
    print(f"  4 pages used {quota_start - quota_pages:.1f} s, "
          f"{len(chosen)} questions used {quota_pages - quota_end:.1f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
