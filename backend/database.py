"""The database: one row per uploaded PDF.

DATABASE_URL decides where it is stored. Without it, we use a small SQLite file, which is
enough to try the backend on a laptop.
"""

import os
import time

from dotenv import load_dotenv
from sqlalchemy import JSON, LargeBinary, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

load_dotenv()
URL = os.environ.get("DATABASE_URL", "sqlite:///backend.db")
# Hosting services write postgresql://, SQLAlchemy also wants the name of the driver
URL = URL.replace("postgresql://", "postgresql+psycopg://", 1)

# pool_pre_ping: a free database sleeps, so check the connection before using it
engine = create_engine(URL, pool_pre_ping=True)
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
    created_at: Mapped[float] = mapped_column(default=time.time)
    # The PDF itself. deferred: only load it when we really need it.
    pdf: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
