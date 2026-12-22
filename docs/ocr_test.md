# Is OCR enough for scanned pages?

So far, our text search could not read scanned pages at all, and the model got the note "this
page has no text". So page pictures won easily on scanned PDFs. That is not a fair comparison,
because most real systems use OCR: a tool that reads the text from a picture. Here we test it.

## Rules, written before the test

1. OCR reads only the 163 pages without text (49 in the first set, 114 in the new set). All
   other pages keep their normal text.
2. The tool is RapidOCR with its English model. We don't change its settings after seeing scores.
3. Same chunk size, same BM25, same RRF, same answer model, same prompt. For the answers, the
   model gets the same 5 pages as before.
4. We run it once and report the result, good or bad. The final system stays as it is.

## What this test can and can't show

- There are only 27 questions about scanned PDFs (10 and 17), and 23 of them have numbers to check.
- We already know the results of the other methods on these questions.
- One OCR tool can't speak for all of them.

## What we expect

1. With OCR, BM25 finds a correct page (top 5) for more than half of the 27 scanned questions.
2. Our final search still finds at least as many of all 288 questions as BM25 with OCR.
3. On scanned PDFs, OCR text gives at least half of the numbers score of page pictures.
4. Page pictures still have a higher numbers score on scanned PDFs than OCR text, because
   OCR loses which label belongs to which bar.

---

# Results

*Everything above was written before the test. Everything below was added after it.*

**3 of 4 expectations were confirmed.**

| # | Expectation | Result | Confirmed? |
|---|---|---|---|
| 1 | BM25 with OCR finds more than half of the 27 scanned questions | 25 of 27 | yes |
| 2 | The final search finds at least as many of all 288 questions | 274, BM25 with OCR 260 | yes |
| 3 | On scanned PDFs, OCR text gives at least half the score of page pictures | 25.0% and 61.6% | **no** |
| 4 | Page pictures are still better on scanned PDFs | +36.6 points (95% range: 18.5 to 55.8) | yes |

## Search: a correct page is in the top 5

| | First 10 PDFs | New 10 PDFs | Scanned questions |
|---|---|---|---|
| BM25 | 83.2% | 78.7% | 0 of 27 |
| BM25 with OCR | 88.8% | 92.1% | 25 of 27 |
| BM25 + ColQwen2 (final) | **93.2%** | **97.6%** | **27 of 27** |
| BM25 with OCR + ColQwen2 | 92.5% | 97.6% | 26 of 27 |

- **OCR closes most of the gap.** Without it, our text baseline was too weak.
- **The final search is still better:** +4.9 points on all 288 questions (95% range: 2.4 to 7.6).
  Most of this comes from PDFs with normal text (+4.6 points, 2.3 to 7.3), not from scanned pages.
- **Adding OCR to the final search does not help.** ColQwen2 already finds these pages.

## Answers: numbers score

| | First 10 PDFs | New 10 PDFs | Scanned PDFs (23 questions) |
|---|---|---|---|
| Page text | 41.8% | 38.8% | 1.1% |
| Page text with OCR | 45.8% | 41.0% | 25.0% |
| Page pictures | **49.3%** | **53.2%** | **61.6%** |

- On the new PDFs, pictures are clearly better than OCR text (+12.2 points, 3.7 to 21.1). On the
  first PDFs, the difference could be luck (+3.5 points, -3.6 to 10.8).
- On scanned PDFs, OCR text reached 37.0% in the first set, but only 17.3% in the new one.
- Every method got the same 5 pages, found by the final search. A system with only text would also
  have to find them itself.
- As a control, we repeated the 35 old answers without OCR. 34 were exactly the same.

## Why OCR text is not enough

OCR often reads the numbers, but loses where they stand in the chart:

- **Question 89:** *What percentage of the pie chart was iOS 9?* The OCR text has "8% ... 51% 41%",
  but not which number belongs to iOS 9. With OCR text the model says 8%, with the picture 51% (correct).
- **Question 527:** *How did the adoption of iOS 8 change from Q2 to Q3?* The OCR text lists all bar
  values together. With OCR text the model says "from 20% to 13%", with the picture "from 29% to 52%" (correct).

But this is not the only reason. In question 29, OCR read "Java 19.8%" and "WP 2.3%" correctly, and
the model still calculated 17.2 instead of 17.5.

**Limits:** one small, free OCR tool and only 23 scanned questions with numbers. A stronger OCR tool
or a model that understands page layout could do better.
