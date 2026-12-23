"""The page "Examples": questions that the real system already answered.

It needs no GPU and no backend, so it always works. The answers are the saved ones from our
tests: 288 questions about 20 PDFs.
"""

import json
import logging
from pathlib import Path
from threading import Lock

import pymupdf
import streamlit as st

from answers import is_not_found
from utils.answer_text import split_answer
from utils.pdf_download import open_archive, save_pdf
from utils.pdf_sets import DOCUMENTS
from website.text import show_answer

LOCK = Lock()  # PyMuPDF can't do two things at the same time, but two visitors can come together

# Each PDF set: its results and its PDFs
SETS = [
    (Path("results"), Path("data/mmdocrag/pdfs")),
    (Path("results_new"), Path("data/mmdocrag_new/pdfs")),
]
SEARCH_FILE = "bm25_image_fair_all_documents.json"
ANSWER_FILE = "answers_Qwen2.5-VL-3B-Instruct.json"

TITLES = {
    "reportq32015-151009093138-lva1-app6891_95": "Scanned slides: Vietnam mobile apps 2015",
    "finalmediafindingspdf-141228031149-conversion-gate02_95": "Scanned slides: Nepal media 2014",
    "nielsen2015musicbizpresentation-final-150526143534-lva1-app6891_95": "Scanned slides: Nielsen music 2015",
    "earlybird-110722143746-phpapp02_95": "Scanned slides: venture capital in Europe 2011",
    "COSTCO_2021_10K": "Costco annual report 2021",
    "NASDAQ_COST_2022": "Costco annual report 2022",
    "NYSE_MCD_2020": "McDonald's annual report 2020",
    "NYSE_UNH_2020": "UnitedHealth annual report 2020",
    "NASDAQ_QCOM_2021": "Qualcomm annual report 2021",
    "NYSE_ACN_2020": "Accenture annual report 2020",
    "W19-5302": "Paper: WMT19 metrics for machine translation",
    "N19-1308": "Paper: information extraction with span graphs",
    "2020.acl-main.45": "Paper: Dice loss for NLP",
    "2020.acl-main.207": "Paper: SPECTER",
    "2307.09288v2": "Paper: Llama 2",
    "PG_2021.03.04_US-Views-on-China_FINAL": "Survey: US views of China, 2021",
    "PG_20.07.30_U.S.-Views-China_final": "Survey: US views of China, 2020",
    "11-21-16-Updated-Post-Election-Release": "Survey: after the 2016 US election",
    "PP_2019.01.17_Trump-economy_FINAL2": "Survey: Trump's third year, 2019",
    "PI_2018.11.19_algorithms_FINAL": "Survey: attitudes toward algorithms, 2018",
}


# --------------------------------------------------------------
# Part 1: Load what the real system saved
# --------------------------------------------------------------


@st.cache_data
def load_questions():
    """Every question with its found pages, the model's answer and the correct answer."""
    questions = []
    for results, _ in SETS:
        rows = json.loads((results / ANSWER_FILE).read_text(encoding="utf-8"))
        answers = {row["q_id"]: row for row in rows if row["setup"] == "page_images"}
        for q in json.loads((results / SEARCH_FILE).read_text(encoding="utf-8"))["questions"]:
            row = answers[q["q_id"]]
            questions.append({**q, "answer": row["answer"], "correct_answer": row["correct_answer"]})
    return questions


def find_pdf(doc_name):
    """The PDFs are not on GitHub. The first visitor who needs one downloads it."""
    folder = next(f for (_, f), names in zip(SETS, DOCUMENTS.values(), strict=True) if doc_name in names)
    path = folder / f"{doc_name}.pdf"
    if not path.exists():
        with open_archive() as archive:
            save_pdf(archive, doc_name, path)
    return path


@st.cache_data(max_entries=200, show_spinner="Loading the pages...")
def page_picture(doc_name, page_id):
    """The page as a PNG picture, 1,200 pixels wide."""
    with LOCK, pymupdf.open(find_pdf(doc_name)) as pdf:
        zoom = 1200 / pdf[page_id].rect.width
        return pdf[page_id].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")


# --------------------------------------------------------------
# Part 2: The page
# --------------------------------------------------------------


def main():
    st.title("Examples")
    st.write("The answers can be in the text, in a table, in a chart or on a scanned page.")

    questions = load_questions()
    left, right = st.columns([1, 2])
    document = left.selectbox("Document", TITLES, format_func=TITLES.get)
    q = right.selectbox(
        "Question",
        [q for q in questions if q["doc_name"] == document],
        format_func=lambda q: q["question"],
    )

    st.subheader(q["question"].strip())
    answer, source = split_answer(q["answer"])
    with st.container(border=True):
        if is_not_found(q["answer"]):
            st.write("The model could not find the answer on these pages.")
        else:
            show_answer(answer)
    st.caption(
        "Saved answer from the real system: it searched all 10 PDFs of this set, found these 5 pages, "
        "and Qwen2.5-VL-3B read them. AI answers can be wrong."
    )

    st.subheader("The pages it used")
    for place, (column, (doc_name, page_id)) in enumerate(
        zip(st.columns(5), q["found_pages"], strict=True), start=1
    ):
        try:
            column.image(page_picture(doc_name, page_id))
        except Exception:  # for example no internet. The answer is still worth showing.
            logging.exception("Page %s of %s", page_id, doc_name)
            column.info("This page can't be shown at the moment.")
        column.markdown(f"**{place}.** {TITLES[doc_name]}, page {page_id + 1}")
        if place == source and not is_not_found(q["answer"]):
            column.markdown(":blue-badge[the model names this page]")

    with st.expander("Is the answer right?"):
        st.markdown("**Correct answer from the dataset**")
        st.text(q["correct_answer"])
        pages = ", ".join(str(page_id + 1) for _, page_id in q["gold_pages"])
        st.write(f"**Page with the evidence:** {pages}")
