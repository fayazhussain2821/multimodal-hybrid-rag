"""Score a search method. Every method uses this file, so the comparison is fair."""

import json
from pathlib import Path

QUESTIONS = Path("data/mmdocrag/questions_10pdfs.jsonl")
RESULTS_DIR = Path("results")
TOP_K = 5


def load_questions():
    """Each question with its gold pages, as (PDF name, page number) pairs."""
    questions = []
    with QUESTIONS.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            gold = {
                (row["doc_name"], quote["page_id"])
                for quote in row["text_quotes"] + row["img_quotes"]
                if quote["quote_id"] in row["gold_quotes"]
            }
            questions.append(
                {
                    "q_id": row["q_id"],
                    "question": row["question"],
                    "doc_name": row["doc_name"],
                    "domain": row["domain"],
                    "gold_pages": sorted(gold),
                }
            )
    return questions


def chunks_to_pages(chunks):
    """Turn ranked chunks into ranked pages. A page counts once, at its best position."""
    return list(dict.fromkeys((chunk["doc_name"], chunk["page_id"]) for chunk in chunks))


def score_question(found_pages, gold_pages):
    gold = set(gold_pages)
    correct = [page in gold for page in found_pages[:TOP_K]]
    return {
        "hit@1": float(any(correct[:1])),  # is the first page correct?
        "hit@5": float(any(correct)),  # is at least one of the five correct?
        "recall@5": sum(correct) / len(gold),  # what share of the gold pages did we find?
        "mrr@5": 1 / (correct.index(True) + 1) if any(correct) else 0.0,  # how high is the first?
    }


def average(rows):
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def print_row(label, scores, count):
    print(f"  {label:<32}{count:>5}" + "".join(f"{value:>10.1%}" for value in scores.values()))


def evaluate(method, setting, questions, found_pages):
    """Score all questions, print a table, and save everything for the dashboard."""
    scores = [score_question(f, q["gold_pages"]) for q, f in zip(questions, found_pages, strict=True)]

    print(f"\n=== {method} | {setting} ===")
    print(f"  {'':<32}{'n':>5}" + "".join(f"{name:>10}" for name in scores[0]))
    print_row("ALL QUESTIONS", average(scores), len(scores))
    by_domain = {}
    for domain in sorted({q["domain"] for q in questions}):
        rows = [s for q, s in zip(questions, scores, strict=True) if q["domain"] == domain]
        by_domain[domain] = average(rows)
        print_row(domain, by_domain[domain], len(rows))

    RESULTS_DIR.mkdir(exist_ok=True)
    report = {
        "method": method,
        "setting": setting,
        "overall": average(scores),
        "by_domain": by_domain,
        "questions": [
            {**q, "found_pages": f[:TOP_K], "scores": s}
            for q, f, s in zip(questions, found_pages, scores, strict=True)
        ],
    }
    path = RESULTS_DIR / f"{method}_{setting}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return scores
