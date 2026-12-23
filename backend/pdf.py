"""Read an uploaded PDF: check it, get its text and turn pages into pictures."""

import io
from threading import Lock

import pymupdf
from PIL import Image

MAX_PAGES = 20
SEARCH_ZOOM = 100 / 72  # 100 dpi, as in colqwen2_pages.ipynb
ANSWER_PIXELS = 1_000_000  # as in answers.ipynb
MAX_PIXELS = 2_400_000  # for unusually big pages; the GPU service allows 2.5 million

# PyMuPDF can't do two things at the same time, but our server can. So they wait in a line.
LOCK = Lock()


class BadPdf(Exception):
    """The PDF can't be used. The message is for the visitor."""


def page_texts(data):
    """The text of every page. Raises BadPdf if we can't use this file."""
    with LOCK:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise BadPdf("This PDF has a password")
                if not 1 <= len(pdf) <= MAX_PAGES:
                    raise BadPdf(f"This PDF has {len(pdf)} pages, the limit is {MAX_PAGES}")
                return [page.get_text() for page in pdf]
        except (RuntimeError, ValueError) as error:  # what PyMuPDF raises for a broken file
            raise BadPdf("This file is not a readable PDF") from error


def page_pictures(data, page_ids, for_answer):
    """PNG files. Search and answers used different picture sizes in our tests, so we keep that."""
    pictures = []
    with LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page_id in page_ids:
            page = pdf[page_id]
            area = page.rect.width * page.rect.height
            zoom = (ANSWER_PIXELS / area) ** 0.5 if for_answer else SEARCH_ZOOM
            zoom = min(zoom, (MAX_PIXELS / area) ** 0.5)
            pixels = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
            file = io.BytesIO()
            Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples).save(file, "PNG")
            pictures.append(file.getvalue())
    return pictures
