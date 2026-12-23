"""The GPU service: the two big models of our RAG on Hugging Face ZeroGPU.

It has three functions, and our backend calls them over the internet:
  embed_pages      page pictures -> ColQwen2 vectors
  embed_question   question      -> ColQwen2 vectors
  answer           question + page pictures -> answer from Qwen2.5-VL

ZeroGPU gives us a GPU only while a function with @spaces.GPU runs. We have a few free minutes
per day, so everything that needs no GPU happens before or after these functions.

Models, prompt and settings are the same as in notebooks/answers.ipynb and colqwen2_pages.ipynb.
"""

import base64
import io
import time

import spaces  # must come before torch

import gradio as gr
import numpy as np
import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder
from transformers import AutoModelForImageTextToText, AutoProcessor

MAX_PAGES = 5  # per call
MAX_PIXELS = 2_500_000  # per picture
MAX_QUESTION = 1_000  # characters

RULES = """Answer the question using only the pages above.
- Use one or two sentences, with the exact numbers and units.
- Check the file name and the year: some pages are about another company or another year.
- The answer may not be printed directly. If you have to compare or calculate, show the numbers you use.
- If the pages have no information about the question, the answer is NOT FOUND.

Reply in exactly this form:
Answer: your answer
Source: page number"""

# ZeroGPU wants the models on "cuda" at the start, it moves them to the real GPU later
colqwen2 = MultiVectorEncoder(
    "vidore/colqwen2-v1.0-hf", device="cuda", model_kwargs={"dtype": torch.bfloat16}
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
qwen = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct", dtype=torch.float16
).to("cuda")


# --------------------------------------------------------------
# Part 1: Check and convert the data (no GPU)
# --------------------------------------------------------------


def read_images(images):
    """Base64 text -> pictures. Bad input stops here, before it costs GPU time."""
    if not 1 <= len(images) <= MAX_PAGES:
        raise gr.Error(f"Send 1 to {MAX_PAGES} pages")
    pictures = []
    for image in images:
        try:
            picture = Image.open(io.BytesIO(base64.b64decode(image)))
            too_big = picture.width * picture.height > MAX_PIXELS  # known before it is unpacked
            if not too_big:
                pictures.append(picture.convert("RGB"))
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            raise gr.Error("A picture can't be read") from error
        if too_big:
            raise gr.Error(f"A picture may have at most {MAX_PIXELS:,} pixels")
    return pictures


def check_question(question):
    question = question.strip()
    if not 1 <= len(question) <= MAX_QUESTION:
        raise gr.Error(f"A question needs 1 to {MAX_QUESTION} characters")
    return question


def pack(vectors):
    """Vectors as text: float16 numbers in base64. Much smaller than a list of numbers."""
    return base64.b64encode(vectors.astype(np.float16).tobytes()).decode()


# --------------------------------------------------------------
# Part 2: The models (GPU). Each one also returns its GPU seconds.
# duration = the most seconds a call may take. A call only starts if we have that much time left
# today, so a small number lets us use more of our free minutes.
# --------------------------------------------------------------


@spaces.GPU(duration=15)
def run_colqwen2(pictures, question):
    start = time.time()
    if pictures:
        vectors = colqwen2.encode_document(pictures, batch_size=4, normalize_embeddings=True)
    else:
        vectors = colqwen2.encode_query([question], normalize_embeddings=True)
    vectors = [v.float().cpu().numpy() for v in vectors]
    return vectors, time.time() - start


@spaces.GPU(duration=20)
def run_qwen(inputs):
    start = time.time()
    inputs = {name: value.to("cuda") for name, value in inputs.items()}
    with torch.inference_mode():
        output = qwen.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.0)
    return output[0].tolist(), time.time() - start


# --------------------------------------------------------------
# Part 3: The three functions of the service
# --------------------------------------------------------------


def embed_pages(images: list[str]) -> dict:
    vectors, seconds = run_colqwen2(read_images(images), None)
    return {"vectors": [pack(v) for v in vectors], "gpu_seconds": round(seconds, 2)}


def embed_question(question: str) -> dict:
    vectors, seconds = run_colqwen2(None, check_question(question))
    return {"vectors": pack(vectors[0]), "gpu_seconds": round(seconds, 2)}


def answer(question: str, images: list[str], names: list[str]) -> dict:
    question, pictures = check_question(question), read_images(images)
    if len(names) != len(pictures):
        raise gr.Error("Every page needs a file name")
    content = []
    for number, (name, picture) in enumerate(zip(names, pictures), start=1):
        content.append({"type": "text", "text": f"Page {number} (file: {name[:200]})\n"})
        content.append({"type": "image", "image": picture})
    content.append({"type": "text", "text": f"\nQuestion: {question}\n\n{RULES}"})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    output, seconds = run_qwen(dict(inputs))
    text = processor.decode(output[inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return {"answer": text.strip(), "gpu_seconds": round(seconds, 2)}


with gr.Blocks(title="Multimodal RAG GPU") as demo:
    gr.Markdown("# Multimodal RAG GPU\nThe service is running. Only the backend uses it.")
    for function in (embed_pages, embed_question, answer):
        gr.api(function, api_name=function.__name__)

if __name__ == "__main__":
    demo.queue(max_size=10).launch()
