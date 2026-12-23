# Does the chat memory help?

A follow-up question like "And from China?" makes no sense alone. So the answer model first
rewrites it into a complete question, with the help of the last three questions and answers.
Then we search with the new question. Here we test if this helps, and if it breaks anything.

## Rules, written before the test

1. We use pairs of questions about the same new PDF. The first question and the answer that our
   system gave are the chat. We don't correct wrong answers, because the live app can't either.
2. **20 follow-ups:** the second question of each pair, made short by hand
   ([follow_ups.json](../follow_ups.json)). We know its correct pages from the dataset.
3. **8 new topics:** the second question is complete and about something else. The rewriting
   should leave it alone.
4. We compare three ways to search inside the PDF: the short question alone (no memory), the
   rewritten question (memory), and the complete question from the dataset (the best case).
5. We run it once, with one prompt, and report the result, good or bad.

## What this test can and can't show

- It only tests the search. If the correct page is missing, the answer can't be right, but the
  correct page alone doesn't make the answer right.
- 20 questions are few, and we wrote the short versions ourselves.

## What we expect

1. With memory, a correct page is in the top 5 for at least 4 more of the 20 follow-ups.
2. The complete question is still at least as good as the rewritten one, because a small model
   sometimes misunderstands the chat.
3. For at least 7 of the 8 new topics, memory gives the same result as the complete question
   (a correct page in the top 5, or not).
4. Rewriting needs less than 2 extra GPU seconds per question.

---

# Results

*Everything above was written before the test. Everything below was added after it.*

**3 of 4 expectations were confirmed, but not the most important one.**

| # | Expectation | Result | Confirmed? |
|---|---|---|---|
| 1 | Memory finds a correct page for at least 4 more of the 20 follow-ups | 2 more | **no** |
| 2 | The complete question is at least as good as the rewritten one | top 5: 20 and 20, first place: 17 and 13 | yes |
| 3 | At least 7 of the 8 new topics give the same result | 7 of 8 | yes |
| 4 | Less than 2 extra GPU seconds | 0.5 seconds | yes |

| 20 follow-ups | Correct page in first place | Correct page in the top 5 |
|---|---|---|
| No memory | 12 | 18 |
| Memory | 13 | **20** |
| Complete question | 17 | 20 |

- **For the search, memory helps only a little.** +10 points in the top 5 (95% range: 0 to 25) could
  be luck.
- **Why no memory is already so good:** we search inside one PDF, and most short questions still
  have the important words, like "retained earnings". Memory helped when these words were missing:
  *"What was the trend since 2018?"* became *"What was the trend in net cash from operating
  activities from 2018 to 2020?"*
- **Memory has a second job that we did not test:** the answer model must know what to look for on
  the page. With only "And from China?", it can't know that we mean revenue.

## Where the rewriting fails

In at least 4 of the 20 follow-ups, the new question means something else, although a correct page
was still found:

| Short question | Rewritten question | Mistake |
|---|---|---|
| And how much did its net assets increase from fiscal 2018? | What was the increase in net assets for the company ...? | "its" was Europe, not the company |
| And for the whole year, compared to 2020? | ... from August 23 to September 26, 2021, compared to the same period in 2020? | the whole year is lost |
| And the version before it in Vietnam, from Q2 to Q3? | What percentage of the global iOS breakdown was iOS 8? | Vietnam and the quarters are lost |
| And what about the PMPM quarterly trend? | ... PMPM (Per Million Population) ... | PMPM means "per member per month" |

It also changed 3 of the 8 complete questions, and one of them for the worse: "total consideration
for business acquisitions" became "total amount spent on buying other companies". The report does
not use this phrase, and the correct page was not found.

**What we do with this:** we keep the memory, because it found a correct page for
every follow-up and costs only half a second. The app shows the rewritten question, so a visitor can see
when it was misunderstood. A bigger model would probably rewrite better.
