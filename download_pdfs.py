"""Step 3a: get 10 PDFs from MMDocRAG, and the questions that belong to them.

All the PDFs are in one 1 GB zip file online. A zip has a table of contents, so
we can open it remotely and fetch only the 10 files we want.
"""

import json
from pathlib import Path

from utils.pdf_download import open_archive, save_pdf
from utils.pdf_sets import DOCUMENTS, PDF_DIR, PDF_SET, QUESTIONS

ALL_QUESTIONS = Path("data/mmdocrag/dev_15.jsonl")


def download_pdfs():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with open_archive() as archive:
        for name in DOCUMENTS[PDF_SET]:
            target = PDF_DIR / f"{name}.pdf"
            if target.exists():
                print(f"  already here  {target.name}")
                continue
            save_pdf(archive, name, target)
            print(f"  {target.stat().st_size / 1e6:>5.1f} MB  {target.name}")


def save_our_questions():
    with ALL_QUESTIONS.open(encoding="utf-8") as file:
        ours = [line for line in file if json.loads(line)["doc_name"] in DOCUMENTS[PDF_SET]]
    QUESTIONS.write_text("".join(ours), encoding="utf-8")
    print(f"\nQuestions about these {len(DOCUMENTS[PDF_SET])} PDFs: {len(ours)}")


if __name__ == "__main__":
    print("Downloading PDFs:")
    download_pdfs()
    save_our_questions()
