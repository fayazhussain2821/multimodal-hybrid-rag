"""The database: one row per uploaded PDF, and one row per question about it.

DATABASE_URL decides where it is stored. Without it, we use a small SQLite file, which is
enough to try the backend on a laptop.
"""

import os
import time

from dotenv import load_dotenv
from sqlalchemy import JSON, ForeignKey, LargeBinary, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

load_dotenv()
URL = os.environ.get("DATABASE_URL", "sqlite:///backend.db")
# Hosting services write postgresql://, SQLAlchemy also wants the name of the driver
URL = URL.replace("postgresql://", "postgresql+psycopg://", 1)

# Neon puts a connection pool in front of the database, and prepared statements can break there
options = {"prepare_threshold": None} if URL.startswith("postgresql") else {}
# pool_pre_ping: a free database sleeps, so check the connection before using it
engine = create_engine(URL, pool_pre_ping=True, connect_args=options)
Session = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)  # random, so nobody can guess it
    name: Mapped[str]
    status: Mapped[str]  # processing, ready or failed
    error: Mapped[str | None]
    page_count: Mapped[int]
    pages_with_text: Mapped[list] = mapped_column(JSON)  # fair RRF needs to know them
    questions: Mapped[int] = mapped_column(default=0)  # how many were asked, also in deleted chats
    created_at: Mapped[float] = mapped_column(default=time.time)
    # The PDF itself. deferred: only load it when we really need it.
    pdf: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)


class Message(Base):
    """One question and its answer. All messages of a document are its chat."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    question: Mapped[str]  # what the visitor wrote
    search_question: Mapped[str]  # the complete question we searched for
    answer: Mapped[str]
    pages: Mapped[list] = mapped_column(JSON)
    seconds: Mapped[float]
    created_at: Mapped[float] = mapped_column(default=time.time)
