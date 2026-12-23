"""Call our GPU service on Hugging Face (space/app.py)."""

import base64
import logging
import os
from functools import lru_cache
from threading import Lock

import numpy as np
from gradio_client import Client

PAGES_PER_CALL = 5  # the limit of the GPU service
PATIENCE = 120  # seconds; a sleeping GPU service needs a while for its first reply

# Calls wait in a line. The Gradio client shares one connection between calls, and when two run
# at the same time, one of them sometimes gets cancelled.
LOCK = Lock()


class GpuError(Exception):
    """The GPU service did not answer. The message is for the visitor."""


class QuotaError(GpuError):
    """Today's free GPU minutes are used up."""


@lru_cache(maxsize=1)
def service():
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


def unpack(text):
    """Text -> vectors, the opposite of pack() in space/app.py."""
    return np.frombuffer(base64.b64decode(text), np.float16).reshape(-1, 128).astype(np.float32)


def as_text(pictures):
    return [base64.b64encode(picture).decode() for picture in pictures]


def embed_pages(pictures):
    return [unpack(v) for v in call("embed_pages", as_text(pictures))["vectors"]]


def embed_question(question):
    return unpack(call("embed_question", question)["vectors"])


def answer(question, pictures, name):
    return call("answer", question, as_text(pictures), [name] * len(pictures))["answer"]
