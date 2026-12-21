"""Step 19: a prototype of our RAG. Choose a question, see the answer and the pages behind it.

The two big models need a GPU, so they don't run here. The app shows the pages and answers
that the real system produced and saved, for 288 questions about 20 PDFs.

    uv run streamlit run app.py
"""

import html
import json
import re
from pathlib import Path

import pymupdf
import streamlit as st

from answers import is_not_found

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


@st.cache_data
def page_picture(doc_name, page_id):
    """The page as a PNG picture, or None if the PDF is not on this computer."""
    for _, folder in SETS:
        path = folder / f"{doc_name}.pdf"
        if path.exists():
            with pymupdf.open(path) as pdf:
                zoom = 1200 / pdf[page_id].rect.width  # every picture is 1,200 pixels wide
                return pdf[page_id].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    return None


def split_answer(text):
    """The model replies "Answer: ... Source: 2". Returns the answer and the page place (1 to 5)."""
    source = re.search(r"\bsource:\D*(\d+)", text, flags=re.IGNORECASE)
    answer = re.split(r"\s*\bsource:", text, flags=re.IGNORECASE)[0]
    answer = re.sub(r"^\s*answer:\s*", "", answer, flags=re.IGNORECASE).strip()
    place = int(source.group(1)) if source else None
    return answer, place


# --------------------------------------------------------------
# Part 2: The page
# --------------------------------------------------------------


def main():
    st.set_page_config(page_title="Ask your PDFs", layout="wide")
    st.title("Ask your PDFs")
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
            # html.escape: a "$" in an answer is money, not the start of a formula
            st.html(f'<div style="font-size: 1.3rem; white-space: pre-wrap">{html.escape(answer)}</div>')
    st.caption(
        "Saved answer from the real system: it searched all 10 PDFs of this set, found these 5 pages, "
        "and Qwen2.5-VL-3B read them. AI answers can be wrong."
    )

    st.subheader("The pages it used")
    for place, (column, (doc_name, page_id)) in enumerate(
        zip(st.columns(5), q["found_pages"], strict=True), start=1
    ):
        picture = page_picture(doc_name, page_id)
        if picture:
            column.image(picture)
        else:
            column.info("The PDF is not on this computer.")
        column.markdown(f"**{place}.** {TITLES[doc_name]}, page {page_id + 1}")
        if place == source and not is_not_found(q["answer"]):
            column.markdown(":blue-badge[the model names this page]")

    with st.expander("Is the answer right?"):
        st.markdown("**Correct answer from the dataset**")
        st.text(q["correct_answer"])
        pages = ", ".join(str(page_id + 1) for _, page_id in q["gold_pages"])
        st.write(f"**Page with the evidence:** {pages}")


if __name__ == "__main__":
    main()
