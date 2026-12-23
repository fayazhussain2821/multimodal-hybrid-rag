"""Step 16: pick the right PDF from the company and the year in the question.

Half of our questions get a page from a wrong PDF in the top 5, for example Costco 2022
instead of Costco 2021. If the question says "Costco" and "2021", we can tell Qdrant to
search only that PDF:
  - company   keep only the PDFs of this company
  - year      if there are several, keep the one for the LAST year in the question,
              because "from 2019 to 2021" is answered in the 2021 report
  - neither   search all PDFs, as before

The filter never looks at the correct PDF. No new model, no upload.

    uv run pdf_filter.py
"""

import re

import bm25
import colqwen2_pages
from clip_pages import evaluate_pages, list_pages
from utils.evaluation import TOP_K, chunks_to_pages, load_questions
from utils.fusion import combine
from utils.vector_db import get_client, load_chunks

# Facts from the first page of each financial report: the company and its financial year.
# The other PDFs do not belong to one company, so the filter never picks them.
REPORTS = {
    "COSTCO_2021_10K": ("costco", 2021),
    "NASDAQ_COST_2022": ("costco", 2022),
    "NYSE_MCD_2020": ("mcdonald", 2020),
    "NYSE_UNH_2020": ("unitedhealth", 2020),
    "NASDAQ_QCOM_2021": ("qualcomm", 2021),
    "NYSE_ACN_2020": ("accenture", 2020),
}


# --------------------------------------------------------------
# Part 1: Question -> PDFs
# --------------------------------------------------------------


def pick_pdfs(question, available):
    """The PDFs this question is about, or an empty list if it does not say."""
    text = question.lower()
    years = [int(year) for year in re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", text)]  # also "FY2021"
    same_company = [name for name in REPORTS if name in available and REPORTS[name][0] in text]
    same_year = [name for name in same_company if years and REPORTS[name][1] == max(years)]
    return same_year or same_company


# --------------------------------------------------------------
# Part 2: Search and look at the wrong PDFs
# --------------------------------------------------------------


def search_pages(client, questions, image_questions, pages_with_text):
    """Our current search: BM25 + ColQwen2 with fair RRF."""
    text = bm25.search(client, questions)
    images = colqwen2_pages.search(client, questions, image_questions)
    return [combine(t, i, pages_with_text, fair=True) for t, i in zip(text, images, strict=True)]


def count_wrong_pdfs(questions, results):
    """Questions with at least one page from a wrong PDF in the top 5."""
    return sum(
        any(page["doc_name"] != q["doc_name"] for page in pages[:TOP_K])
        for q, pages in zip(questions, results, strict=True)
    )


if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    pages = list_pages()
    pages_with_text = set(chunks_to_pages(load_chunks()))
    _, image_questions = colqwen2_pages.load_embeddings(pages, questions)

    available = {page["doc_name"] for page in pages}
    filtered = [{**q, "only_pdfs": pick_pdfs(q["question"], available)} for q in questions]
    picked = [q for q in filtered if q["only_pdfs"]]
    print(f"Questions: {len(questions)}")
    print(f"  name a company:              {len(picked)}")
    print(f"  narrowed down to one PDF:    {sum(len(q['only_pdfs']) == 1 for q in picked)}")
    print(f"  the correct PDF was removed: {sum(q['doc_name'] not in q['only_pdfs'] for q in picked)}")

    before = search_pages(client, questions, image_questions, pages_with_text)
    after = search_pages(client, filtered, image_questions, pages_with_text)
    print("\nQuestions with a page from a wrong PDF in the top 5")
    print(f"  without the filter: {count_wrong_pdfs(questions, before)}")
    print(f"  with the filter:    {count_wrong_pdfs(questions, after)}")

    evaluate_pages("pdf_filter", "all_documents", questions, after)
