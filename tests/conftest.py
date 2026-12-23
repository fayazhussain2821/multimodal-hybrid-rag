"""Shared by the tests: a fake GPU service, a Qdrant in memory and a small test database.

The database is in memory too. TEST_DATABASE_URL runs the same tests on a real PostgreSQL.
"""

import os

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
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
        self.last_history = None

    @staticmethod
    def vector(number):
        return np.eye(128, dtype=np.float32)[[number]]

    def embed_pages(self, pictures):
        vectors = [self.vector(self.pages + i) for i in range(len(pictures))]
        self.pages += len(pictures)
        return vectors

    def embed_question(self, question, history):
        """Like the real service: a follow-up question becomes a complete one."""
        self.last_history = history
        if history and question.startswith("And"):
            question = f"{history[-1][0]} {question}"
        digits = "".join(c for c in question if c.isdigit())
        return question, self.vector(int(digits) if digits else 99)

    def answer(self, question, pictures, name):
        self.last_answer = (question, len(pictures), name)
        return "Answer: 500 million\nSource: 1"


@pytest.fixture
def fake_gpu(monkeypatch):
    fake = FakeGpu()
    for name in ("embed_pages", "embed_question", "answer"):
        monkeypatch.setattr(gpu, name, getattr(fake, name))
    monkeypatch.setattr(gpu, "wake_up", lambda: None)
    return fake


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(search, "client", lambda: client)
    return client


@pytest.fixture
def api(monkeypatch, fake_gpu, qdrant):
    monkeypatch.delenv("BACKEND_KEY", raising=False)
    if url := os.environ.get("TEST_DATABASE_URL"):
        engine = create_engine(url)
    else:
        engine = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    monkeypatch.setattr(main, "engine", engine)
    database.Session.configure(bind=engine)
    with TestClient(main.app) as client:
        yield client
    database.Base.metadata.drop_all(engine)
    engine.dispose()


def upload(api, data, name="report_2020.pdf"):
    return api.post("/documents", files={"file": (name, data, "application/pdf")})
