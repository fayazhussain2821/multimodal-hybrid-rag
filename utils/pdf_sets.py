"""Which PDFs are we working with, and where do their files go?

  first  the 10 PDFs we used while building every method
  new    10 PDFs we never looked at, to check that our findings hold

Every script uses the first set, unless you write PDF_SET=new in front:

    uv run bm25.py
    PDF_SET=new uv run bm25.py
"""

import os
from pathlib import Path

DOCUMENTS = {
    # Chosen by hand: a mix of types, so that one kind of PDF does not decide every result.
    "first": [
        # Financial reports: mostly big tables. Two are Costco from different years,
        # so search has to find the right YEAR, not just the right company.
        "COSTCO_2021_10K",
        "NASDAQ_COST_2022",
        "NYSE_MCD_2020",
        # Academic papers: short, with tables and figures.
        "W19-5302",
        "N19-1308",
        "2020.acl-main.45",
        # Research reports and slides: charts and figures. Two are about US views of China.
        "PG_2021.03.04_US-Views-on-China_FINAL",
        "PG_20.07.30_U.S.-Views-China_final",
        "11-21-16-Updated-Post-Election-Release",
        "finalmediafindingspdf-141228031149-conversion-gate02_95",
    ],
    # Drawn at random inside each group. The rule is in docs/new_pdfs_test.md.
    "new": [
        # Financial reports
        "NYSE_UNH_2020",
        "NASDAQ_QCOM_2021",
        "NYSE_ACN_2020",
        # Academic papers
        "2020.acl-main.207",
        "2307.09288v2",
        # Research reports with text
        "PP_2019.01.17_Trump-economy_FINAL2",
        "PI_2018.11.19_algorithms_FINAL",
        # Scanned slides without any text
        "nielsen2015musicbizpresentation-final-150526143534-lva1-app6891_95",
        "reportq32015-151009093138-lva1-app6891_95",
        "earlybird-110722143746-phpapp02_95",
    ],
}

# No page of these PDFs has text, so text search can never find them.
SCANNED_PDFS = {
    "finalmediafindingspdf-141228031149-conversion-gate02_95",
    "nielsen2015musicbizpresentation-final-150526143534-lva1-app6891_95",
    "reportq32015-151009093138-lva1-app6891_95",
    "earlybird-110722143746-phpapp02_95",
}

PDF_SET = os.environ.get("PDF_SET", "first")
if PDF_SET not in DOCUMENTS:
    raise SystemExit(f"PDF_SET must be one of {list(DOCUMENTS)}, not {PDF_SET!r}")
if PDF_SET != "first":
    print(f"[PDF set: {PDF_SET}]")

# Each set has its own data folder, results folder and Qdrant collections.
SUFFIX = "" if PDF_SET == "first" else f"_{PDF_SET}"
DATA_DIR = Path(f"data/mmdocrag{SUFFIX}")
RESULTS_DIR = Path(f"results{SUFFIX}")
PDF_DIR = DATA_DIR / "pdfs"
QUESTIONS = DATA_DIR / "questions_10pdfs.jsonl"
