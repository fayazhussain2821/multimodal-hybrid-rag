# Multimodal Hybrid RAG

[![tests](https://github.com/fayazhussain2821/multimodal-hybrid-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/fayazhussain2821/multimodal-hybrid-rag/actions/workflows/tests.yml)

Chat with a PDF, even if the answer is in a **table**, in a **chart** or on a **scanned page**.

**[Try it online](https://multimodal-rag-hybrid.streamlit.app)** (free servers, so the first visit can take a minute or two)

![A question about a chart on a scanned slide, the five pages found and the correct answer 17.5%](docs/images/demo_chart.png)

## Results on 10 new PDFs

| | Text only | Text + OCR | This system |
|---|---|---|---|
| A correct page is in the top 5 | 78.7% | 92.1% | **97.6%** |
| Correct numbers in the answer | 38.8% | 41.0% | **53.2%** |

- I built the system on 10 PDFs and tested it on 10 new ones, with 288 questions in total from
  [MMDocRAG](https://huggingface.co/datasets/MMDocIR/MMDocRAG).
- I chose the final search after seeing both sets, so 97.6% may be a little too good.
- The search is strong. The small answer model is now the weakest part.

## How it works

1. **BM25** searches by words, and **ColQwen2** searches by how a page looks, so it also finds charts
   and scans.
2. **Fair RRF** combines both rankings. This is my small change to a standard method: a scanned page is
   no longer punished for having no text. It raised the top-5 score from 86.6% to 97.6%.
3. **Qwen2.5-VL-3B** looks at pictures of the five best pages and writes the answer.

```mermaid
flowchart LR
    V([Visitor]) --> W[Website<br/>Streamlit]
    W --> B[Backend<br/>FastAPI in Docker, on Render]
    B --> G[GPU service<br/>ColQwen2 + Qwen2.5-VL<br/>on Hugging Face ZeroGPU]
    B --> Q[(Qdrant<br/>search)]
    B --> P[(PostgreSQL<br/>PDFs and chats)]
```

## The live app

![A follow-up question, how the app understood it, the answer and the five pages](docs/images/chat.png)

- Upload a PDF (up to 20 pages), ask follow-up questions and check the pages behind each answer.
- The free GPU allows about 35 questions a day for everybody together. The saved examples always work.
- Please don't upload private documents.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). These work right away:

```bash
uv sync
uv run pytest             # the automatic tests
uv run leaderboard.py     # all search methods in one table
```

The setup for the live app and all experiments is in [docs/details.md](docs/details.md).

## Read more

- [All results, failures and what did not help](docs/details.md)
- Tests with expectations written first: [new PDFs](docs/new_pdfs_test.md), [answers](docs/final_test.md),
  [OCR](docs/ocr_test.md), [chat memory](docs/memory_test.md)
- [Is Qdrant fast enough?](docs/qdrant_speed.md)
