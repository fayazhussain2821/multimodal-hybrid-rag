"""Tests for the website. It talks to our real backend code, only the GPU service is fake."""

import zipfile

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import CASH, STAFF, make_pdf, upload
from website import api as website_api


@pytest.fixture
def site(api, monkeypatch):
    monkeypatch.setattr(website_api, "client", lambda: api)
    # It runs in its own thread, and must not use the test server while that one shuts down
    monkeypatch.setattr(website_api, "wake_up", lambda: None)

    def page():
        from website import chat

        chat.main()

    return AppTest.from_function(page, default_timeout=20)


def all_text(site):
    """Everything a visitor can read."""
    parts = [*site.markdown, *site.caption, *site.info, *site.warning, *site.error]
    return "\n".join([part.value for part in parts] + [part.proto.body for part in site.get("html")])


def open_pdf(site, api, *texts):
    document_id = upload(api, make_pdf(*texts)).json()["id"]
    site.query_params["document"] = document_id
    return document_id


def click(site, label):
    return next(button for button in site.button if button.label == label).click().run()


def test_upload_and_chat(site, fake_gpu):
    site.run()
    site.file_uploader[0].upload("report_2020.pdf", make_pdf(STAFF, CASH), "application/pdf")
    click(site, "Read this PDF")
    assert not site.exception
    assert "report_2020" in all_text(site)

    site.chat_input[0].set_value("What is the cash flow?").run()
    site.chat_input[0].set_value("And last year?").run()
    assert not site.exception
    text = all_text(site)
    assert "500 million" in text
    assert "What is the cash flow? And last year?" in text  # how we understood the follow-up
    assert text.count("Pages I looked at, best first: 2") == 2
    assert len(site.chat_message) == 4


def test_upload_needs_a_good_pdf(site):
    click(site.run(), "Read this PDF")
    assert "Choose a PDF first" in all_text(site)
    site.file_uploader[0].upload("bad.pdf", b"not a pdf", "application/pdf")
    click(site, "Read this PDF")
    assert "This file is not a readable PDF" in all_text(site)


def test_new_chat_and_delete(site, api):
    document_id = open_pdf(site, api, CASH)
    site.run()
    site.chat_input[0].set_value("cash").run()
    assert len(site.chat_message) == 2
    click(site, "New chat")
    assert len(site.chat_message) == 0

    click(site, "Delete this PDF")
    assert api.get(f"/documents/{document_id}").status_code == 404
    assert len(site.file_uploader) == 1


@pytest.mark.parametrize("wrong", ["00000000-0000-4000-8000-000000000000", "../users"])
def test_wrong_link_leads_to_the_upload(site, wrong):
    site.query_params["document"] = wrong
    site.run()
    assert not site.exception
    assert len(site.file_uploader) == 1


def test_text_can_not_change_the_page(site, api, fake_gpu, monkeypatch):
    monkeypatch.setattr("backend.gpu.answer", lambda *inputs: "Answer: <b>$5</b> to $6")
    open_pdf(site, api, CASH)
    site.run()
    site.chat_input[0].set_value("<script>cash</script>").run()
    text = all_text(site)
    assert "&lt;b&gt;$5&lt;/b&gt; to $6" in text
    assert "<script>" not in text


def test_no_gpu_time_left(site, api, monkeypatch):
    from backend import gpu

    def no_time_left(*inputs):
        raise gpu.QuotaError("Today's free GPU time is used up. Please come back tomorrow.")

    open_pdf(site, api, CASH)
    monkeypatch.setattr(gpu, "embed_question", no_time_left)
    site.run()
    site.chat_input[0].set_value("cash").run()
    assert not site.exception
    assert "come back tomorrow" in all_text(site)


def test_backend_is_asleep(site, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(refuse))
    monkeypatch.setattr(website_api, "client", lambda: client)
    site.query_params["document"] = "00000000-0000-4000-8000-000000000000"
    site.run()
    assert not site.exception
    assert "try again in a minute" in all_text(site)


def test_wake_up_never_fails(monkeypatch):
    visited = []

    def refuse(request):
        visited.append(request.url.path)
        raise httpx.ConnectError("refused")

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(refuse))
    monkeypatch.setattr(website_api, "client", lambda: client)
    website_api.wake_up()
    assert visited == ["/health"]


def test_question_limit_is_visible(site, api, monkeypatch):
    open_pdf(site, api, CASH)
    site.run()
    assert "15 left" in site.chat_input[0].placeholder
    for _ in range(15):
        site.chat_input[0].set_value("cash").run()
    assert site.chat_input[0].disabled


def test_examples_work_without_internet(monkeypatch, tmp_path):
    from website import examples

    def no_internet():
        raise OSError("no internet")

    monkeypatch.setattr(examples, "SETS", [(results, tmp_path) for results, _ in examples.SETS])
    monkeypatch.setattr(examples, "open_archive", no_internet)
    examples.page_picture.clear()

    def page():
        from website import examples

        examples.main()

    site = AppTest.from_function(page, default_timeout=30).run()
    assert not site.exception
    assert len(site.selectbox) == 2
    assert "can't be shown" in all_text(site)


def test_example_pdf_is_downloaded_once(monkeypatch, tmp_path):
    from website import examples

    file = tmp_path / "archive.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("doc_pdfs/W19-5302.pdf", make_pdf(CASH))
    monkeypatch.setattr(examples, "SETS", [(r, tmp_path / r) for r, _ in examples.SETS])
    monkeypatch.setattr(examples, "open_archive", lambda: zipfile.ZipFile(file))
    path = examples.find_pdf("W19-5302")
    assert path.read_bytes().startswith(b"%PDF")
    file.unlink()
    assert examples.find_pdf("W19-5302") == path


def test_whole_app_starts(monkeypatch):
    monkeypatch.setattr(website_api, "wake_up", lambda: None)
    site = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not site.exception
