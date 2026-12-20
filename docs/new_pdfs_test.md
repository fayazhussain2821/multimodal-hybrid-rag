# Do our findings hold on new PDFs?

We built every method while looking at the results on the first 10 PDFs. We also
designed "fair RRF" after seeing normal RRF fail on them. So we repeat the whole
experiment once on 10 PDFs whose search results we have never seen.

## Rules, written before the test

1. No method and no setting changes: same chunk size, same models, `RRF_K = 60`, same reranking depth of 20.
2. We run it once and report the result, good or bad.

## How the new PDFs were chosen

At random (seed 0), using only facts about the documents and never a search score:

| Group | Drawn | From | Rule |
|---|---|---|---|
| Financial reports | 3 | 7 | at least 20 questions |
| Academic papers | 2 | 14 | at least 5 questions |
| Research reports with text | 2 | 13 | at least 4 questions |
| Scanned slides without text | 3 | 8 | at least 4 questions |

All have at most 110 pages, so that ColQwen2 fits into a free Colab session. We did
not check the page counts of some large financial PDFs, so they could not be drawn.
There are 3 scanned PDFs instead of 1, because fair RRF is made for them. That makes
the overall averages of the two sets hard to compare directly. Compare the methods
inside one set, and look at readable and scanned PDFs separately.

## What we expect

1. Reranking raises hit@1 compared with RRF alone.
2. Adding ColQwen2 pages (`rerank_image_fair`) beats text search alone (`rrf_rerank`) in hit@5.
3. Fair RRF finds more scanned pages than normal RRF and loses nothing on readable PDFs.
4. Hybrid search with a reranker is not clearly better than BM25 with a reranker.
