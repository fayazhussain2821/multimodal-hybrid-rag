"""Step 3a: get 10 PDFs from MMDocRAG, and the questions that belong to them.

All the PDFs are in one 1 GB zip file online. A zip has a table of contents, so
we can open it remotely and fetch only the 10 files we want.
"""

import json
import zipfile
from pathlib import Path

from huggingface_hub import HfFileSystem

from utils.pdf_sets import DOCUMENTS, PDF_DIR, PDF_SET, QUESTIONS

ZIP_FILE = "datasets/MMDocIR/MMDocRAG/doc_pdfs.zip"
ALL_QUESTIONS = Path("data/mmdocrag/dev_15.jsonl")


def download_pdfs():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with HfFileSystem().open(ZIP_FILE) as remote_file, zipfile.ZipFile(remote_file) as archive:
        for name in DOCUMENTS[PDF_SET]:
            target = PDF_DIR / f"{name}.pdf"
            if target.exists():
                print(f"  already here  {target.name}")
                continue
            content = archive.read(f"doc_pdfs/{name}.pdf")
            target.write_bytes(content)
            print(f"  {len(content) / 1e6:>5.1f} MB  {target.name}")


def save_our_questions():
    with ALL_QUESTIONS.open(encoding="utf-8") as file:
        ours = [line for line in file if json.loads(line)["doc_name"] in DOCUMENTS[PDF_SET]]
    QUESTIONS.write_text("".join(ours), encoding="utf-8")
    print(f"\nQuestions about these {len(DOCUMENTS[PDF_SET])} PDFs: {len(ours)}")


if __name__ == "__main__":
    print("Downloading PDFs:")
    download_pdfs()
    save_our_questions()
