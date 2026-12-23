"""Talk to our backend (backend/main.py)."""

import os
from functools import lru_cache

import httpx

WAKE_UP = 90  # seconds; a free server sleeps when nobody uses it, and needs about a minute to start
ANSWER = 240  # seconds; other visitors may be waiting for the GPU too


class ApiError(Exception):
    """Something went wrong. The message is for the visitor."""


class Gone(ApiError):
    """The PDF was deleted, or the link is wrong."""


@lru_cache(maxsize=1)
def client():
    return httpx.Client(
        base_url=os.environ.get("BACKEND_URL", "http://localhost:8000"),
        headers={"X-API-Key": os.environ.get("BACKEND_KEY", "")},
    )


def call(method, path, seconds=WAKE_UP, **options):
    try:
        response = client().request(method, path, timeout=seconds, **options)
    except httpx.HTTPError as error:
        raise ApiError("The server does not answer. It may be starting: try again in a minute.") from error
    if response.is_success:
        return response
    try:
        message = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        message = None
    if not isinstance(message, str):  # not one of our own messages
        message = "Something went wrong. Please try again in a minute."
    raise (Gone if response.status_code == 404 else ApiError)(message)


def wake_up():
    """Start a sleeping server while the visitor still chooses a PDF."""
    try:
        call("GET", "/health")
    except ApiError:
        pass  # only a help, the visitor will see an error when it matters


def upload(name, data):
    return call("POST", "/documents", files={"file": (name, data, "application/pdf")}).json()


def document(document_id):
    return call("GET", f"/documents/{document_id}").json()


def delete_document(document_id):
    call("DELETE", f"/documents/{document_id}")


def messages(document_id):
    return call("GET", f"/documents/{document_id}/messages").json()


def new_chat(document_id):
    call("DELETE", f"/documents/{document_id}/messages")


def ask(document_id, question):
    path = f"/documents/{document_id}/questions"
    return call("POST", path, ANSWER, json={"question": question}).json()


def page_picture(document_id, number):
    return call("GET", f"/documents/{document_id}/pages/{number}").content
