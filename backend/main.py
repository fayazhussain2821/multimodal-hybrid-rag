"""Steps 23 and 24: the backend. Upload a PDF, then chat about it.

    uv run uvicorn backend.main:app --reload

Then open http://localhost:8000/docs to try it in the browser.

Processing a PDF takes a while. So an upload only saves the PDF and returns an id at once, and
the work happens in the background. The visitor asks for the status until it is "ready".
"""

import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import PurePath
from threading import Thread
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    Security,
    UploadFile,
)
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, StringConstraints, field_validator
from sqlalchemy import delete, func, select, update

from backend import gpu, pdf, search
from backend.database import Base, Document, Message, Session, engine
from utils.answer_text import split_answer

MAX_MB = 10
MAX_BYTES = MAX_MB * 1024 * 1024
MAX_DOCUMENTS = 20  # at the same time, because our free storage is small
KEEP_SECONDS = 24 * 60 * 60  # after one day, we delete a PDF and everything we made from it
MAX_QUESTIONS = 15  # per PDF, because all visitors share about 35 questions a day
MEMORY = 3  # a follow-up question can use the last 3 questions and answers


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
    Thread(target=gpu.wake_up, daemon=True).start()
    yield


def check_key(key: Annotated[str | None, Security(APIKeyHeader(name="X-API-Key", auto_error=False))]):
    """Online, only our website knows the key. So nobody else can use up our GPU minutes.

    Without BACKEND_KEY there is no check, which is practical on your own computer.
    """
    expected = os.environ.get("BACKEND_KEY")
    if expected and not secrets.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(401, "Wrong or missing key")


app = FastAPI(title="Multimodal Hybrid RAG", lifespan=lifespan)
documents = APIRouter(prefix="/documents", dependencies=[Depends(check_key)])


def delete_document_data(document_id):
    search.delete(document_id)
    with Session.begin() as db:
        db.scalar(select(Document.id).where(Document.id == document_id).with_for_update())
        db.execute(delete(Message).where(Message.document_id == document_id))
        db.execute(delete(Document).where(Document.id == document_id))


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
    questions: int  # how many were asked
    max_questions: int = MAX_QUESTIONS


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


    @field_validator("question")
    @classmethod
    def no_zero_bytes(cls, text):
        if "\0" in text:  # PostgreSQL can't store them
            raise ValueError("The question has a character that is not allowed")
        return text


class ChatMessage(BaseModel):
    question: str
    search_question: str  # shows the visitor how we understood a follow-up question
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


@documents.post("", status_code=202)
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
        questions=0,
        pdf=data,
    )
    with Session.begin() as db:
        if db.scalar(select(func.count(Document.id))) >= MAX_DOCUMENTS:
            raise HTTPException(503, "Too many documents at the moment. Please try again later.")
        db.add(document)
    tasks.add_task(process, document.id, data, texts)
    return DocumentInfo.model_validate(document, from_attributes=True)


@documents.get("/{document_id}")
def document_status(document_id: str) -> DocumentInfo:
    return DocumentInfo.model_validate(get_document(document_id), from_attributes=True)


@documents.delete("/{document_id}", status_code=204)
def delete_document(document_id: str):
    get_document(document_id)
    delete_document_data(document_id)


@documents.get("/{document_id}/pages/{number}", response_class=Response)
def page_picture(document_id: str, number: int):
    """One page as a picture, so that the visitor can check the answer."""
    document = get_document(document_id)
    if document.status != "ready" or not 1 <= number <= document.page_count:
        raise HTTPException(404, "This page does not exist")
    picture = pdf.page_pictures(get_pdf(document_id), [number - 1], for_answer=True)[0]
    return Response(picture, media_type="image/png")


# --------------------------------------------------------------
# Part 4: Ask a question. The chat is saved, so that follow-up questions work.
# --------------------------------------------------------------


def count_question(document_id):
    """Count first, then answer: many questions at the same moment can't get around the limit."""
    with Session.begin() as db:
        counted = db.execute(
            update(Document)
            .where(Document.id == document_id, Document.questions < MAX_QUESTIONS)
            .values(questions=Document.questions + 1)
        )
    if counted.rowcount == 0:
        raise HTTPException(429, f"The limit is {MAX_QUESTIONS} questions per PDF")


def give_question_back(document_id):
    with Session.begin() as db:
        db.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(questions=Document.questions - 1)
        )


def last_messages(document_id):
    with Session() as db:
        newest_first = db.scalars(
            select(Message)
            .where(Message.document_id == document_id)
            .order_by(Message.id.desc())
            .limit(MEMORY)
        ).all()
    return newest_first[::-1]


def save_message(message):
    with Session.begin() as db:
        # Lock the document, so that nobody can delete it at this moment
        if db.get(Document, message.document_id, with_for_update=True) is None:
            raise HTTPException(404, "This document was deleted")
        db.add(message)


@documents.post("/{document_id}/questions")
def ask(document_id: str, body: Question) -> ChatMessage:
    start = time.time()
    document = get_document(document_id)
    if document.status != "ready":
        raise HTTPException(409, document.error or "This document is not ready yet")
    count_question(document_id)
    history = [[m.search_question, m.answer] for m in last_messages(document_id)]
    try:
        question, vectors = gpu.embed_question(body.question, history)
        found = search.find_pages(document_id, question, vectors, document.pages_with_text)
        pictures = pdf.page_pictures(get_pdf(document_id), found, for_answer=True)
        reply = gpu.answer(question, pictures, document.name)
    except gpu.GpuError as error:
        give_question_back(document_id)
        status = 429 if isinstance(error, gpu.QuotaError) else 503
        raise HTTPException(status, str(error)) from error
    message = Message(
        document_id=document_id,
        question=body.question,
        search_question=question,
        answer=split_answer(reply)[0],
        pages=[page_id + 1 for page_id in found],
        seconds=round(time.time() - start, 1),
    )
    save_message(message)
    return ChatMessage.model_validate(message, from_attributes=True)


@documents.get("/{document_id}/messages")
def chat(document_id: str) -> list[ChatMessage]:
    """The whole chat, oldest message first."""
    get_document(document_id)
    with Session() as db:
        messages = db.scalars(
            select(Message).where(Message.document_id == document_id).order_by(Message.id)
        ).all()
    return [ChatMessage.model_validate(m, from_attributes=True) for m in messages]


@documents.delete("/{document_id}/messages", status_code=204)
def new_chat(document_id: str):
    """Forget the chat, but keep the PDF."""
    get_document(document_id)
    with Session.begin() as db:
        db.execute(delete(Message).where(Message.document_id == document_id))


app.include_router(documents)


@app.get("/health")
def health():
    """Open for everybody: Render checks it, and the website uses it to wake up the server."""
    return {"status": "ok"}
