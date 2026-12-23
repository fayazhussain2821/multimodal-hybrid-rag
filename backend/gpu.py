"""Call our GPU service on Hugging Face (space/app.py)."""

import base64
import logging
import os
import time
from functools import lru_cache
from threading import Lock

import numpy as np
import httpx
from gradio_client import Client
from huggingface_hub import get_space_runtime

PAGES_PER_CALL = 5  # the limit of the GPU service
PATIENCE = 120  # seconds; a sleeping GPU service needs a while for its first reply

# Calls wait in a line. The Gradio client shares one connection between calls, and when two run
# at the same time, one of them sometimes gets cancelled.
LOCK = Lock()


class GpuError(Exception):
    """The GPU service did not answer. The message is for the visitor."""


class QuotaError(GpuError):
    """Today's free GPU minutes are used up."""


def wait_until_awake(space, token):
    """After two days without visitors, Hugging Face puts the service to sleep. A visit wakes it."""
    for _ in range(60):  # 5 minutes
        stage = str(get_space_runtime(space, token=token).stage)
        if stage == "RUNNING":
            return
        if "ERROR" in stage or stage == "PAUSED":  # waiting doesn't help
            break
        if stage == "SLEEPING":
            address = f"https://{space.replace('/', '-').replace('_', '-').lower()}.hf.space"
            try:
                httpx.get(address, headers={"Authorization": f"Bearer {token}"}, timeout=10)
            except httpx.HTTPError:
                pass  # it is not awake yet, so an error is normal
        time.sleep(5)
    raise TimeoutError(f"The GPU service is {stage}")


@lru_cache(maxsize=1)
def service():
    wait_until_awake(os.environ["HF_SPACE"], os.environ["HF_TOKEN"])
    return Client(
        os.environ["HF_SPACE"],
        token=os.environ["HF_TOKEN"],
        verbose=False,
        httpx_kwargs={"timeout": PATIENCE},
    )


def call(name, *inputs):
    try:
        with LOCK:
            return service().predict(*inputs, api_name=f"/{name}")
    except Exception as error:  # the client raises many different kinds of errors
        logging.exception("GPU service, function %s", name)
        service.cache_clear()  # connect again next time, the service may have restarted
        if "quota" in str(error).lower():
            raise QuotaError("Today's free GPU time is used up. Please come back tomorrow.") from error
        raise GpuError("The GPU service is not available. Please try again in a minute.") from error


def wake_up():
    """Connect before the first visitor needs it. Uses no GPU time."""
    try:
        with LOCK:
            service()
    except Exception:
        logging.exception("Could not wake up the GPU service")  # the next call tries again


def unpack(text):
    """Text -> vectors, the opposite of pack() in space/app.py."""
    return np.frombuffer(base64.b64decode(text), np.float16).reshape(-1, 128).astype(np.float32)


def as_text(pictures):
    return [base64.b64encode(picture).decode() for picture in pictures]


def embed_pages(pictures):
    return [unpack(v) for v in call("embed_pages", as_text(pictures))["vectors"]]


def embed_question(question, history):
    """Returns the question we search for and its vectors. With a chat, the question is rewritten."""
    result = call("embed_question", question, history)
    return result["question"], unpack(result["vectors"])


def answer(question, pictures, name):
    return call("answer", question, as_text(pictures), [name] * len(pictures))["answer"]
