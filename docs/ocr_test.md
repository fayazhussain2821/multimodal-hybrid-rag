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
