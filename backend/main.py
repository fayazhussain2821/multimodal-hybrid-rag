"""Step 23: the backend. Upload a PDF, then ask questions about it.

    uv run uvicorn backend.main:app --reload

Then open http://localhost:8000/docs to try it in the browser.

Processing a PDF takes a while. So an upload only saves the PDF and returns an id at once, and
the work happens in the background. The visitor asks for the status until it is "ready".
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import PurePath
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import func, select, update

from backend import gpu, pdf, search
from backend.database import Base, Document, Session, engine
from utils.answer_text import split_answer

MAX_MB = 10
MAX_BYTES = MAX_MB * 1024 * 1024
MAX_DOCUMENTS = 20  # at the same time, because our free storage is small
KEEP_SECONDS = 24 * 60 * 60  # after one day, we delete a PDF and everything we made from it


# --------------------------------------------------------------
# Part 1: Start of the server, and old PDFs
# --------------------------------------------------------------


@asynccontextmanager
async def lifespan(_):
    Base.metadata.create_all(engine)
    search.create_collections()
    with Session.begin() as db:  # work that a restart interrupted will never finish
        db.execute(
            update(Document)
            .where(Document.status == "processing")
            .values(status="failed", error="The server restarted. Please upload the PDF again.")
        )
    delete_old_documents()
    yield


app = FastAPI(title="Multimodal Hybrid RAG", lifespan=lifespan)


def delete_document_data(document_id):
    search.delete(document_id)
    with Session.begin() as db:
        if document := db.get(Document, document_id):
            db.delete(document)


def delete_old_documents():
    with Session() as db:
        old = db.scalars(
            select(Document.id).where(Document.created_at < time.time() - KEEP_SECONDS)
        ).all()
    for document_id in old:
        delete_document_data(document_id)


# --------------------------------------------------------------
# Part 2: What the backend sends and receives
# --------------------------------------------------------------


class DocumentInfo(BaseModel):
    id: str
    name: str
    status: str
    error: str | None
    page_count: int


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Answer(BaseModel):
    answer: str
    pages: list[int]  # the pages the model saw, best first. The first page of the PDF is 1.
    seconds: float


def get_document(document_id):
    with Session() as db:
        document = db.get(Document, document_id)
    if document is None or document.created_at < time.time() - KEEP_SECONDS:
        raise HTTPException(404, "This document does not exist (anymore)")
    return document


def get_pdf(document_id):
    with Session() as db:
        return db.scalar(select(Document.pdf).where(Document.id == document_id))


# --------------------------------------------------------------
# Part 3: Upload and process a PDF
# --------------------------------------------------------------


@app.middleware("http")
async def stop_big_uploads(request: Request, call_next):
    """Refuse a file that is much too big before we receive it."""
    size = request.headers.get("content-length", "0")
    if size.isdigit() and int(size) > MAX_BYTES + 10_000:  # a form is a bit bigger than its file
        return JSONResponse({"detail": f"The limit is {MAX_MB} MB"}, status_code=413)
    return await call_next(request)


def process(document_id, data, texts):
    """Runs in the background, after the visitor got the id."""
    values = {"status": "ready"}
    try:
        values["pages_with_text"] = search.store_text(document_id, texts)
        for start in range(0, len(texts), gpu.PAGES_PER_CALL):
            page_ids = range(start, min(start + gpu.PAGES_PER_CALL, len(texts)))
            pictures = pdf.page_pictures(data, page_ids, for_answer=False)
            search.store_pages(document_id, page_ids, gpu.embed_pages(pictures))
    except Exception as error:
        logging.exception("Processing %s", document_id)
        message = str(error) if isinstance(error, gpu.GpuError) else "This PDF could not be processed"
        values = {"status": "failed", "error": message, "pdf": b""}
    with Session.begin() as db:
        found = db.execute(update(Document).where(Document.id == document_id).values(**values))
    if values["status"] == "failed" or found.rowcount == 0:  # 0: deleted while we were working
        search.delete(document_id)


def clean_name(filename):
    """The model sees the file name, because it often holds the company and the year."""
    name = "".join(c for c in PurePath(filename or "").stem if c.isprintable())
    return name.strip()[:100] or "document"


@app.post("/documents", status_code=202)
def upload_document(file: UploadFile, tasks: BackgroundTasks) -> DocumentInfo:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"The limit is {MAX_MB} MB")
    try:
        texts = pdf.page_texts(data)
    except pdf.BadPdf as error:
        raise HTTPException(400, str(error)) from error

    delete_old_documents()
    document = Document(
        id=str(uuid.uuid4()),
        name=clean_name(file.filename),
        status="processing",
        page_count=len(texts),
        pages_with_text=[],
        pdf=data,
    )
    with Session.begin() as db:
        if db.scalar(select(func.count(Document.id))) >= MAX_DOCUMENTS:
            raise HTTPException(503, "Too many documents at the moment. Please try again later.")
        db.add(document)
    tasks.add_task(process, document.id, data, texts)
    return DocumentInfo.model_validate(document, from_attributes=True)


@app.get("/documents/{document_id}")
def document_status(document_id: str) -> DocumentInfo:
    return DocumentInfo.model_validate(get_document(document_id), from_attributes=True)


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str):
    get_document(document_id)
    delete_document_data(document_id)


@app.get("/documents/{document_id}/pages/{number}", response_class=Response)
def page_picture(document_id: str, number: int):
    """One page as a picture, so that the visitor can check the answer."""
    document = get_document(document_id)
    if document.status != "ready" or not 1 <= number <= document.page_count:
        raise HTTPException(404, "This page does not exist")
    picture = pdf.page_pictures(get_pdf(document_id), [number - 1], for_answer=True)[0]
    return Response(picture, media_type="image/png")


# --------------------------------------------------------------
# Part 4: Ask a question
# --------------------------------------------------------------


@app.post("/documents/{document_id}/questions")
def ask(document_id: str, body: Question) -> Answer:
    start = time.time()
    document = get_document(document_id)
    if document.status != "ready":
        raise HTTPException(409, document.error or "This document is not ready yet")
    try:
        vectors = gpu.embed_question(body.question)
        found = search.find_pages(document_id, body.question, vectors, document.pages_with_text)
        pictures = pdf.page_pictures(get_pdf(document_id), found, for_answer=True)
        reply = gpu.answer(body.question, pictures, document.name)
    except gpu.QuotaError as error:
        raise HTTPException(429, str(error)) from error
    except gpu.GpuError as error:
        raise HTTPException(503, str(error)) from error
    return Answer(
        answer=split_answer(reply)[0],
        pages=[page_id + 1 for page_id in found],
        seconds=round(time.time() - start, 1),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
