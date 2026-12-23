"""Tests for the backend. They need no internet: Qdrant runs in memory and the GPU service is fake.

    uv run pytest
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, update
from sqlalchemy.pool import StaticPool

from backend import database, gpu, main, search

CASH = "The company reports cash flow from operating activities of 500 million dollars this year"
STAFF = "The number of employees grew in every region and reached a new record in the last quarter"


def make_pdf(*texts, **options):
    with pymupdf.open() as pdf:
        for text in texts:
            pdf.new_page().insert_text((50, 50), text, fontsize=8)
        return pdf.tobytes(**options)


class FakeGpu:
    """Page number i of an upload and the question "page i" get the same vector, so they match."""

    def __init__(self):
        self.pages = 0
        self.last_answer = None

    @staticmethod
    def vector(number):
        return np.eye(128, dtype=np.float32)[[number]]

    def embed_pages(self, pictures):
        vectors = [self.vector(self.pages + i) for i in range(len(pictures))]
        self.pages += len(pictures)
        return vectors

    def embed_question(self, question):
        digits = "".join(c for c in question if c.isdigit())
        return self.vector(int(digits) if digits else 99)

    def answer(self, question, pictures, name):
        self.last_answer = (question, len(pictures), name)
        return "Answer: 500 million\nSource: 1"


@pytest.fixture
def fake_gpu(monkeypatch):
    fake = FakeGpu()
    for name in ("embed_pages", "embed_question", "answer"):
        monkeypatch.setattr(gpu, name, getattr(fake, name))
    return fake


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(search, "client", lambda: client)
    return client


@pytest.fixture
def api(monkeypatch, fake_gpu, qdrant):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    monkeypatch.setattr(main, "engine", engine)
    database.Session.configure(bind=engine)
    with TestClient(main.app) as client:
        yield client


def upload(api, data, name="report_2020.pdf"):
    return api.post("/documents", files={"file": (name, data, "application/pdf")})


def points(qdrant):
    return qdrant.count(search.CHUNKS).count, qdrant.count(search.PAGES).count


def test_upload_and_ask(api, fake_gpu):
    created = upload(api, make_pdf(STAFF, CASH))
    assert created.status_code == 202
    assert created.json()["status"] == "processing"
    url = f"/documents/{created.json()['id']}"
    assert api.get(url).json()["status"] == "ready"

    reply = api.post(f"{url}/questions", json={"question": " What is the cash flow? "}).json()
    assert reply["answer"] == "500 million"
    assert reply["pages"][0] == 2  # visitors count from 1
    assert fake_gpu.last_answer == ("What is the cash flow?", 2, "report_2020")

    picture = api.get(f"{url}/pages/2")
    assert picture.headers["content-type"] == "image/png"
    assert api.get(f"{url}/pages/3").status_code == 404


def test_scanned_page_is_found_by_its_picture(api):
    url = f"/documents/{upload(api, make_pdf(CASH, '', STAFF)).json()['id']}"
    reply = api.post(f"{url}/questions", json={"question": "1"}).json()
    assert reply["pages"][0] == 2


def test_a_question_only_sees_its_own_pdf(api, qdrant):
    first = upload(api, make_pdf(CASH, CASH, CASH)).json()["id"]
    second = upload(api, make_pdf(STAFF)).json()["id"]
    reply = api.post(f"/documents/{second}/questions", json={"question": "cash flow 0"}).json()
    assert reply["pages"] == [1]

    assert api.delete(f"/documents/{first}").status_code == 204
    assert api.get(f"/documents/{first}").status_code == 404
    assert points(qdrant) == (1, 1)  # the other PDF is still there


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"this is not a pdf", 400),
        (b"", 400),
        (make_pdf(*["page"] * 21), 400),
        (make_pdf(CASH, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y"), 400),
        (b"x" * (main.MAX_BYTES + 1), 413),
        (b"x" * (main.MAX_BYTES + 20_000), 413),
    ],
    ids=["no pdf", "empty", "too many pages", "password", "too big", "much too big"],
)
def test_bad_files_are_refused(api, qdrant, data, status):
    assert upload(api, data).status_code == status
    assert points(qdrant) == (0, 0)


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_bad_questions_are_refused(api, question):
    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    assert api.post(f"{url}/questions", json={"question": question}).status_code == 422


def test_failed_processing_leaves_nothing_behind(api, qdrant, monkeypatch):
    def no_time_left(pictures):
        raise gpu.QuotaError("No GPU time left")

    monkeypatch.setattr(gpu, "embed_pages", no_time_left)
    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    assert api.get(url).json()["status"] == "failed"
    assert api.get(url).json()["error"] == "No GPU time left"
    assert api.post(f"{url}/questions", json={"question": "cash"}).status_code == 409
    assert points(qdrant) == (0, 0)


@pytest.mark.parametrize(
    ("message", "status"), [("You have exceeded your GPU quota", 429), ("Connection lost", 503)]
)
def test_gpu_errors_become_clear_messages(api, monkeypatch, message, status):
    class Broken:
        def predict(self, *inputs, api_name):
            raise RuntimeError(message)

    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    broken = lambda: Broken()  # noqa: E731
    broken.cache_clear = lambda: None
    monkeypatch.setattr(gpu, "service", broken)
    monkeypatch.setattr(gpu, "embed_question", lambda q: gpu.call("embed_question", q))
    reply = api.post(f"{url}/questions", json={"question": "cash"})
    assert reply.status_code == status
    assert message not in reply.text  # no internal details for visitors


def test_gpu_calls_wait_in_a_line(monkeypatch):
    class Slow:
        running = threading.Semaphore(1)

        def predict(self, *inputs, api_name):
            assert self.running.acquire(blocking=False), "two calls at the same time"
            time.sleep(0.02)
            self.running.release()
            return inputs[0]

    monkeypatch.setattr(gpu, "service", Slow)
    monkeypatch.setattr(gpu.service, "cache_clear", lambda: None, raising=False)
    with ThreadPoolExecutor(5) as visitors:
        assert list(visitors.map(lambda i: gpu.call("embed_question", i), range(10))) == list(range(10))


def test_old_documents_are_deleted(api, qdrant):
    old = upload(api, make_pdf(CASH)).json()["id"]
    with database.Session.begin() as db:
        db.execute(
            update(database.Document).values(created_at=time.time() - main.KEEP_SECONDS - 1)
        )
    assert api.get(f"/documents/{old}").status_code == 404
    new = upload(api, make_pdf(STAFF)).json()["id"]  # an upload also cleans up
    with database.Session() as db:
        assert db.get(database.Document, old) is None
        assert db.get(database.Document, new) is not None
    assert points(qdrant) == (1, 1)


def test_too_many_documents(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_DOCUMENTS", 1)
    assert upload(api, make_pdf(CASH)).status_code == 202
    assert upload(api, make_pdf(CASH)).status_code == 503


def test_delete_during_processing(api, qdrant, monkeypatch):
    def deleted_meanwhile(pictures):
        with database.Session.begin() as db:
            db.delete(db.query(database.Document).one())
        return [np.ones((1, 128), dtype=np.float32) for _ in pictures]

    monkeypatch.setattr(gpu, "embed_pages", deleted_meanwhile)
    upload(api, make_pdf(CASH))
    assert points(qdrant) == (0, 0)
