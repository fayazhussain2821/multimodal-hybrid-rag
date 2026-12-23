"""Tests for the backend. They need no internet, see conftest.py.

    uv run pytest
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from sqlalchemy import update

from backend import database, gpu, main, search
from tests.conftest import CASH, STAFF, make_pdf, upload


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


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001, "a\0b"])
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
    monkeypatch.setattr(gpu, "embed_question", lambda *inputs: gpu.call("embed_question", *inputs))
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


def test_follow_up_questions_use_the_chat(api, fake_gpu):
    url = f"/documents/{upload(api, make_pdf(STAFF, CASH)).json()['id']}"
    first = api.post(f"{url}/questions", json={"question": "What is the cash flow?"}).json()
    assert fake_gpu.last_history == []
    assert first["search_question"] == first["question"]

    second = api.post(f"{url}/questions", json={"question": "And last year?"}).json()
    assert fake_gpu.last_history == [["What is the cash flow?", "500 million"]]
    assert second["question"] == "And last year?"
    assert second["search_question"] == "What is the cash flow? And last year?"
    assert fake_gpu.last_answer[0] == second["search_question"]
    assert second["pages"][0] == 2  # "cash flow" comes from the chat

    assert api.get(f"{url}/messages").json() == [first, second]


def test_memory_is_short_and_can_be_cleared(api, fake_gpu):
    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    for number in range(main.MEMORY + 2):
        api.post(f"{url}/questions", json={"question": f"cash {number}"})
    assert [q for q, _ in fake_gpu.last_history] == ["cash 1", "cash 2", "cash 3"]

    assert api.delete(f"{url}/messages").status_code == 204
    assert api.get(f"{url}/messages").json() == []
    api.post(f"{url}/questions", json={"question": "cash"})
    assert fake_gpu.last_history == []


def test_chats_are_separate_and_deleted_with_their_pdf(api, fake_gpu):
    first = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    second = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    api.post(f"{first}/questions", json={"question": "cash"})
    api.post(f"{second}/questions", json={"question": "cash"})
    assert fake_gpu.last_history == []  # it does not know the other chat

    assert api.delete(first).status_code == 204
    assert len(api.get(f"{second}/messages").json()) == 1
    with database.Session() as db:
        assert db.query(database.Message).count() == 1


def test_a_failed_answer_is_not_saved(api, monkeypatch):
    def no_time_left(*inputs):
        raise gpu.QuotaError("No GPU time left")

    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"
    monkeypatch.setattr(gpu, "answer", no_time_left)
    assert api.post(f"{url}/questions", json={"question": "cash"}).status_code == 429
    assert api.get(f"{url}/messages").json() == []


def test_document_deleted_while_answering(api, monkeypatch):
    document = upload(api, make_pdf(CASH)).json()["id"]

    def slow_answer(*inputs):
        main.delete_document_data(document)
        return "Answer: too late"

    monkeypatch.setattr(gpu, "answer", slow_answer)
    assert api.post(f"/documents/{document}/questions", json={"question": "cash"}).status_code == 404
    with database.Session() as db:
        assert db.query(database.Message).count() == 0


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


def test_key_protects_everything_except_health(api, monkeypatch):
    document = upload(api, make_pdf(CASH)).json()["id"]
    monkeypatch.setenv("BACKEND_KEY", "secret")
    paths = [route.path for route in main.documents.routes]
    assert len(paths) == 7
    for route in main.documents.routes:
        url = route.path.format(document_id=document, number=1)
        for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": "é".encode()}):
            assert api.request(next(iter(route.methods)), url, headers=headers).status_code == 401
    assert api.get("/health").status_code == 200
    assert api.get(f"/documents/{document}", headers={"X-API-Key": "secret"}).status_code == 200


def test_question_limit(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_QUESTIONS", 2)
    url = f"/documents/{upload(api, make_pdf(CASH)).json()['id']}"

    def ask():
        return api.post(f"{url}/questions", json={"question": "cash"}).status_code

    def broken(*inputs):
        raise gpu.GpuError("Not available")

    with monkeypatch.context() as patch:
        patch.setattr(gpu, "answer", broken)
        assert ask() == 503  # does not count
    assert ask() == 200
    api.delete(f"{url}/messages")  # a new chat does not reset the limit
    assert ask() == 200
    assert ask() == 429
    assert api.get(url).json()["questions"] == 2


def test_waits_for_a_sleeping_gpu_service(monkeypatch):
    stages = iter(["SLEEPING", "RUNNING_APP_STARTING", "RUNNING"])
    visits = []
    monkeypatch.setattr(
        gpu, "get_space_runtime", lambda space, token: SimpleNamespace(stage=next(stages))
    )
    monkeypatch.setattr(gpu.httpx, "get", lambda address, **options: visits.append(address))
    monkeypatch.setattr(gpu.time, "sleep", lambda seconds: None)
    gpu.wait_until_awake("Name/my_space", "token")
    assert visits == ["https://name-my-space.hf.space"]
    assert list(stages) == []


def test_does_not_wait_for_a_broken_gpu_service(monkeypatch):
    monkeypatch.setattr(
        gpu, "get_space_runtime", lambda space, token: SimpleNamespace(stage="RUNTIME_ERROR")
    )
    with pytest.raises(TimeoutError):
        gpu.wait_until_awake("name/space", "token")
