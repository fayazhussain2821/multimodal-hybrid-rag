# Final test: are the answers still good on new PDFs?

We wrote the generation prompt while looking at answers about the first 10 PDFs. So the
real test is 10 PDFs whose answers we have never seen.

## Rules, written before the test

1. Nothing changes: same search (BM25 + ColQwen2 with fair RRF, top 5 pages), same model
   (Qwen2.5-VL-3B-Instruct), same prompt, same picture size, same scoring.
2. We run it once and report the result, good or bad.

## What this test can and can't show

- **The answers** are a fair test: no answer about these PDFs has been seen.
- **The search** is not: we chose BM25 + ColQwen2 after seeing its search results on both
  PDF sets. Its hit@5 of 97.6% here may be a little too good.
- **The score** is rough. It checks which share of the correct numbers is in the answer.
  Only 98 of the 127 questions have numbers to check (84 readable, 14 scanned).
- We don't use the LLM judge, because it failed our check twice.

## What we expect

On the first PDFs: no pages 0.0%, page text 41.8%, page pictures 49.3%, correct pages 60.3%.

1. Without pages, the model finds almost no correct numbers (below 10%).
2. Over all questions, page pictures beat page text.
3. On readable PDFs alone, page pictures are not clearly better than page text.
4. With the correct pages, the answers are better than with the pages we found.

## One technical change during the test

The first try stopped with "out of memory" on the first question with page pictures. We had
seen two replies by then, both NOT FOUND, and no score. We now split the same model over
Kaggle's two GPUs. The model, prompt, pages and picture size stay the same.
