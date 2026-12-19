"""Step 3a: get 10 PDFs from MMDocRAG, and the questions that belong to them.

All the PDFs are in one 1 GB zip file online. A zip has a table of contents, so
we can open it remotely and fetch only the 10 files we want.
"""

import json
import zipfile
from pathlib import Path

from huggingface_hub import HfFileSystem

ZIP_FILE = "datasets/MMDocIR/MMDocRAG/doc_pdfs.zip"
ALL_QUESTIONS = Path("data/mmdocrag/dev_15.jsonl")
OUR_QUESTIONS = Path("data/mmdocrag/questions_10pdfs.jsonl")
PDF_DIR = Path("data/mmdocrag/pdfs")

# A mix of types, so that one kind of PDF does not decide every result.
DOCUMENTS = [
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
]


def download_pdfs():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with HfFileSystem().open(ZIP_FILE) as remote_file, zipfile.ZipFile(remote_file) as archive:
        for name in DOCUMENTS:
            target = PDF_DIR / f"{name}.pdf"
            if target.exists():
                print(f"  already here  {target.name}")
                continue
            content = archive.read(f"doc_pdfs/{name}.pdf")
            target.write_bytes(content)
            print(f"  {len(content) / 1e6:>5.1f} MB  {target.name}")


def save_our_questions():
    with ALL_QUESTIONS.open(encoding="utf-8") as file:
        ours = [line for line in file if json.loads(line)["doc_name"] in DOCUMENTS]
    OUR_QUESTIONS.write_text("".join(ours), encoding="utf-8")
    print(f"\nQuestions about these {len(DOCUMENTS)} PDFs: {len(ours)}")


if __name__ == "__main__":
    print("Downloading PDFs:")
    download_pdfs()
    save_our_questions()
