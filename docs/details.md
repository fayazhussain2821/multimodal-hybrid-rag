# Details

The [README](../README.md) is the short version. Here are all results and how to run everything.

## The parts

| Part | What it does | Why I chose it |
|---|---|---|
| **BM25** | Finds pages that contain the words of the question | Strong on names and numbers, and needs no model |
| **ColQwen2** | Compares the question with about 750 small areas of each page picture | Can find tables, charts and scanned pages |
| **Fair RRF** | Combines both rankings | Normal RRF punishes scanned pages (see below) |
| **Qdrant** | Stores all vectors | Handles sparse vectors (BM25) and many vectors per page (ColQwen2) |
| **Qwen2.5-VL-3B** | Looks at the five page pictures and writes the answer | Open model that fits on a free GPU |

**Fair RRF** is my small change to a standard method. RRF gives a page points for its place in each
ranking and adds them up. A scanned page has no text, so BM25 can never find it, and it can only
collect points from one search. Fair RRF takes the **average** over the searches that are able to
find the page. On the new PDFs, this raised the top-5 score from 86.6% to 97.6%.

## Which search works best?

![Bar chart: the final search finds a correct page more often than five other methods on both PDF sets](images/graph_search.png)

- **Page pictures made the biggest difference.** BM25 + ColQwen2 beats BM25 alone by 18.9 points on
  the new PDFs (95% range: 12.6 to 26.0).
- **ColQwen2 alone is almost as good.** On the new PDFs, adding BM25 helped with only one more
  question out of 127, which could be luck.
- **Adding BGE-M3 to BM25 did not clearly help**, although this is the usual "hybrid search".

## What should the model see?

![Bar chart: page pictures give better answers than page text, and only the correct pages give the best answers](images/graph_answers.png)

- **The model needs the search.** Without pages, it finds almost no correct numbers.
- **Pictures beat text**, by 14.4 points on the new PDFs (95% range: 5.4 to 23.8). The clear gain is
  on scanned pages. On PDFs with text, the difference could be luck.
- **Finding the page is not enough.** Search is right 97.6% of the time, but only 53.2% of the correct
  numbers are in the answers. The model is now the weakest part, not the search.

## Is OCR enough?

OCR reads the text from a picture, so it is the usual way to handle scanned pages. I tested it on the
163 pages without text:

| Questions about scanned PDFs | Text only | Text + OCR | This system |
|---|---|---|---|
| A correct page is in the top 5 (27 questions) | 0 | 25 | **27** |
| Correct numbers in the answer (23 questions) | 1.1% | 25.0% | **61.6%** |

- **For finding pages, OCR is almost enough.** If you can't use a GPU, BM25 with OCR is a good choice.
- **For answers, it is not.** OCR reads the numbers in a chart, but often loses which number belongs
  to which bar. The model needs the picture.

I used one small, free OCR tool. A stronger one could do better.
Details: [docs/ocr_test.md](ocr_test.md).

## Where it fails

![A question about cash flow where the system gives a wrong answer](images/demo_failure.png)

The question is about UnitedHealth's cash flow. The answer is wrong, and the pages show why. The
report has two tables with the same line, "Cash flows from operating activities":

| Page | Table | 2018 → 2020, in millions | Place in the search |
|---|---|---|---|
| 98 | Parent company only | $6,099 → $8,842 (used by the model) | 1st |
| 58 | Whole group | **$15,713 → $22,174 (correct)** | 3rd |

The model read real numbers, but from the wrong table. When it saw only the correct page, it found
the right numbers. Another weakness: with page pictures, the model never said "NOT FOUND" on the new
PDFs, so a wrong answer comes without a warning.

## What I tried that did not help

| Idea | Result on the first 10 PDFs |
|---|---|
| CLIP for page pictures | Found a correct page for only 24.2% of the questions, ColQwen2 for 91.3% |
| Picking the PDF by company and year | hit@1 rose from 59.0% to 59.6%, which could be luck |
| A second LLM (phi-4) as judge | Agreed with my own labels in only 78.0% and 72.5% of the cases, so I don't use it |

## Is Qdrant fast enough?

![Line chart: exact search gets slower with more vectors, HNSW stays fast](images/graph_qdrant.png)

With 150,000 vectors, HNSW is 10 times faster than comparing every vector and still finds 99.6% of
the best results. With this project's small collections, exact search is already fast enough.
Details: [docs/qdrant_speed.md](qdrant_speed.md).

## Another example: a table in an annual report

Question: *How did the revenue from handsets compare across the years 2019, 2020, and 2021?*

![The five pages found for the handset question and the correct answer from a Qualcomm table](images/demo_table.png)

## The live app

- **Upload:** the backend answers at once and reads the PDF in the background.
- **Chat memory:** a follow-up like "And on the English WSJ dataset?" is first rewritten into a complete
  question. The app shows how it understood you. In [my test](memory_test.md) with 20 follow-ups,
  memory found a correct page for 20 instead of 18, which could be luck. A small model also changed the
  meaning of at least 4 questions.
- **Same results online:** before I used the GPU service, I checked it against saved results. On 5
  questions, the answers got the same score as in my tests.
- **Free, but limited:** the GPU works for 5 minutes per day, which is enough for about 35 questions
  from all visitors together. Each PDF can get 15 questions.
- **Your PDF:** a question only searches its own PDF. After one day a PDF can't be opened anymore, and
  it is deleted when the server cleans up. Please don't upload private documents.

## How I tested it

- **Two PDF sets.** I made all the choices on the first 10 PDFs, except one: I picked the final search
  after seeing both sets, so its score on the new PDFs may be a little too good. The answers are a
  fair test.
- **Expectations first.** I wrote down what I expected before each test on the new PDFs. In the search
  test, 3 of 4 were confirmed. In the answer test, 4 of 4. In the OCR test on both sets, 3 of 4.
  See [docs/new_pdfs_test.md](new_pdfs_test.md), [docs/final_test.md](final_test.md) and
  [docs/ocr_test.md](ocr_test.md).
- **Automatic tests.** GitHub runs the tests of the backend and the website after every push, also with a
  real PostgreSQL. The GPU service is replaced by a fake one there.
- **Luck check.** Every important difference has a 95% range (paired bootstrap).

**Limits:** 20 PDFs are a small test. The answer score is rough, because it only checks if the correct
numbers are in the answer (108 questions in the first set, 98 in the new one).

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and a free [Qdrant Cloud](https://cloud.qdrant.io/) cluster.
Create a file called `.env` with `QDRANT_URL=...` and `QDRANT_API_KEY=...`, then:

```bash
uv sync
uv run hf download MMDocIR/MMDocRAG dev_15.jsonl --repo-type dataset --local-dir data/mmdocrag
uv run explore_data.py       # look at the questions
uv run download_pdfs.py      # the 10 PDFs
uv run prepare_chunks.py     # PDF text -> chunks
uv run bm25.py               # store the chunks in Qdrant and test BM25
```

The models run in the notebooks on a free GPU (Colab or Kaggle). Each notebook says which files it
needs and which script comes next. These work right away, because the results are in this repository:

```bash
uv run leaderboard.py                       # all search methods in one table
uv run compare.py bm25 bm25_image_fair      # two methods, question by question
uv run pytest                               # the tests of the live app
```

Put `PDF_SET=new` in front of a command to use the 10 new PDFs.

**The live app on your computer** also needs [Docker](https://www.docker.com/) and your own copy of the
GPU service: create a Gradio Space with ZeroGPU on Hugging Face and upload the folder `space/`. Add
`HF_SPACE=name/space` and `HF_TOKEN=...` to `.env`, then:

```bash
docker compose up --build          # the backend and its database
uv run streamlit run app.py        # the website, in a second terminal
```

## Files

| Files | What they do |
|---|---|
| `explore_data.py`, `download_pdfs.py`, `check_pages.py`, `prepare_chunks.py` | Prepare the data |
| `bm25.py`, `dense.py`, `clip_pages.py`, `colqwen2_pages.py` | One search method each |
| `hybrid.py`, `rerank.py`, `multimodal.py`, `pdf_filter.py` | Combine and improve the searches |
| `answers.py`, `judge.py`, `label_answers.py` | Check the answers |
| `ocr.py` | Test OCR for scanned pages |
| `leaderboard.py`, `compare.py`, `qdrant_speed.py`, `charts.py` | Compare and show the results |
| `app.py`, `website/` | The website |
| `backend/`, `Dockerfile`, `compose.yaml`, `render.yaml` | The backend and how to run it |
| `space/` | The GPU service |
| `check_space.py`, `check_memory.py`, `follow_ups.json` | Test the GPU service and the chat memory |
| `tests/` | Automatic tests |
| `utils/` | Shared code: PDF sets, Qdrant, scores |
| `notebooks/` | Everything that needs a GPU |
| `results/`, `results_new/` | Saved results for the first and the new PDFs |
