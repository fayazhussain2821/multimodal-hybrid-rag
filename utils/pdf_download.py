"""Get single PDFs of the dataset from Hugging Face, without its whole 1 GB zip file."""

import os
import tempfile
import zipfile
from contextlib import contextmanager

from huggingface_hub import HfFileSystem

ZIP_FILE = "datasets/MMDocIR/MMDocRAG/doc_pdfs.zip"


@contextmanager
def open_archive():
    with HfFileSystem().open(ZIP_FILE) as remote_file, zipfile.ZipFile(remote_file) as archive:
        yield archive


def save_pdf(archive, name, target):
    """Write to a temporary file first, so that nobody ever reads a half-finished PDF."""
    content = archive.read(f"doc_pdfs/{name}.pdf")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
        file.write(content)
    os.replace(file.name, target)
