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
seen two replies by then, both NOT FOUND, and no score. The notebook now computes attention
in smaller pieces. This is the same maths with less memory, apart from tiny rounding
differences. The model, prompt, pages and picture size stay the same.

## Results

All 508 answers were made in one run on a free T4 GPU. Numbers score:

| Setup | First PDFs (108 questions) | New PDFs (98 questions) |
|---|---|---|
| no pages | 0.0% | 0.7% |
| page text | 41.8% | 38.8% |
| page pictures | 49.3% | 53.2% |
| correct pages (pictures) | 60.3% | 64.7% |

| Expectation | Result on the new PDFs | Confirmed? |
|---|---|---|
| 1. No pages: below 10% | 0.7% | yes |
| 2. Pictures beat text overall | +14.4 points (95% range +5.4 to +23.8) | yes |
| 3. Not clearly better on readable PDFs | +6.0 points (95% range -2.5 to +14.7) | yes |
| 4. Correct pages beat the pages we found | +11.4 points (95% range +4.6 to +18.8) | yes |

## What we learn

- **The results hold on new PDFs.** The order of the four setups is the same as before.
- **Most of the clear gain from pictures comes from scanned PDFs** (1.8% to 66.7%, only 14
  questions). Scanned pages have no text, so text RAG can't read them. We did not try OCR.
- **On readable PDFs, pictures may help a little, but we can't be sure.** "Not clearly
  better" does not prove that both are equal.
- **Finding the page is not enough.** Search finds a correct page for 97.6% of the questions,
  but the answers are still better when the model gets only the correct pages. The extra
  pages are a likely reason.
- **Even with the correct pages, the score is only 64.7%.** The small model misreads or
  miscalculates, and our rough score also misses some correct answers, for example when the
  same number is written in another unit.
- **With pictures, the model never says NOT FOUND** (0.0%, page text 10.2%). So it gives
  wrong answers without a warning. A real product would need a way to notice this.
- **Pictures are slower:** 22.7 seconds for a typical question, page text 13.5 seconds.
