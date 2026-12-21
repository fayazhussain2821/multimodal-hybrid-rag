# Qdrant speed: exact search or HNSW?

- **Exact search** compares the question with every vector. It never misses anything.
- **HNSW** is a map between similar vectors. The search checks only a few of them, so it is
  faster but can miss some. `hnsw_ef` says how many candidates it keeps while searching.

Run it with `uv run qdrant_speed.py`. It uses 200 searches, one after the other, on the free
Qdrant cluster. The vectors are real ColQwen2 vectors, each for a small area of a page.

## Results

Qdrant's own time for a typical search (median), and the share of the true 10 best vectors found:

| Search | 10,000 vectors | 50,000 vectors | 150,000 vectors |
|---|---|---|---|
| exact | 0.60 ms, 100% | 2.34 ms, 100% | 6.56 ms, 100% |
| HNSW, ef 16 | 0.27 ms, 91.0% | 0.31 ms, 92.7% | 0.32 ms, 90.0% |
| HNSW, ef 64 | 0.42 ms, 98.6% | 0.47 ms, 98.9% | 0.47 ms, 98.7% |
| HNSW, ef 128 | 0.59 ms, 99.5% | 0.68 ms, 99.4% | 0.64 ms, 99.6% |
| HNSW, ef 256 | 0.86 ms, 99.9% | 1.05 ms, 100.0% | 1.02 ms, 99.8% |
| building the index | 5 s | 34 s | 122 s |

## What we expected

| Expectation | Result |
|---|---|
| 1. Our 1,285 text chunks have no HNSW index, so "exact" and "normal" are the same | half right: same results and same speed, but Qdrant reports 1,285 indexed vectors |
| 2. Exact search gets much slower with more vectors, HNSW does not | yes: 11 times slower, HNSW almost the same |
| 3. A higher `hnsw_ef` finds more but takes longer | yes |
| 4. For our text chunks, the internet takes longer than the search | yes: 0.5 of about 15 ms |

About expectation 1: `indexed_vectors_count` does not prove that a search uses HNSW. Our
ColQwen2 pages also show 448 indexed vectors, although we turned HNSW off for them. Our text
vectors are about 5,100 KB, and Qdrant prefers to compare everything below its
`full_scan_threshold` of 10,000 KB. The equal times fit this.

## What we learn

- **At 150,000 vectors, HNSW with ef 128 is 10 times faster** and still finds 99.6%.
- **At 10,000 vectors it brings little:** with ef 128 it is as fast as exact search, and with
  ef 256 it is slower.
- **Our project doesn't need HNSW.** We have a few thousand text chunks and about 1,000 pages.
- **HNSW is not free:** the index takes time to build, needs memory, and has to be kept up to date.

Limits: one run on a small free cluster, one search at a time, and vectors with 128 numbers.
