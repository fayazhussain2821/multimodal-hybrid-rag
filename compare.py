"""Compare two search methods on the same questions.

Two averages can be close for two reasons: both methods find the same answers, or
each finds different ones. Only a question-by-question comparison can tell.

    uv run compare.py bm25 bge_m3
    uv run compare.py bm25 bge_m3 --inside
"""

import argparse
import json

import numpy as np

from utils.evaluation import RESULTS_DIR

SAMPLES = 10_000
EXAMPLES = 3


def load_result(method, setting):
    path = RESULTS_DIR / f"{method}_{setting}.json"
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def column(questions, metric):
    return np.array([q["scores"][metric] for q in questions])


# --------------------------------------------------------------
# Part 1: Is the difference real, or luck?
# --------------------------------------------------------------


def likely_range(differences):
    """The 95% range of the average difference (a paired bootstrap).

    We pretend to repeat the experiment many times, each time drawing questions at
    random from our own. If the range contains 0, the winner could be luck.
    """
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(differences), size=(SAMPLES, len(differences)))
    return np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])


def print_differences(name_a, name_b, a, b):
    print(f"  {'':<12}{name_a:>15}{name_b:>15}{'change':>10}   95% range of the change")
    for metric in a[0]["scores"]:
        scores_a, scores_b = column(a, metric), column(b, metric)
        change = scores_b - scores_a
        low, high = likely_range(change)
        verdict = "could be luck" if low <= 0 <= high else "clear difference"
        print(
            f"  {metric:<12}{scores_a.mean():>15.1%}{scores_b.mean():>15.1%}"
            f"{100 * change.mean():>+10.1f}   {100 * low:+.1f} to {100 * high:+.1f}  ({verdict})"
        )


# --------------------------------------------------------------
# Part 2: Who finds what?
# --------------------------------------------------------------


def print_overlap(name_a, name_b, a, b):
    """Count the questions with a correct page in the top 5, for each method."""
    hit_a, hit_b = column(a, "hit@5") == 1, column(b, "hit@5") == 1
    domains = np.array([q["domain"] for q in a])
    groups = {"ALL QUESTIONS": domains != ""} | {d: domains == d for d in sorted(set(domains))}

    print(f"\n  {'Correct page in the top 5':<32}{'both':>6}{'only ' + name_a:>20}{'only ' + name_b:>20}{'neither':>9}")
    for label, group in groups.items():
        counts = [hit_a & hit_b, hit_a & ~hit_b, ~hit_a & hit_b, ~hit_a & ~hit_b]
        both, only_a, only_b, neither = [int((count & group).sum()) for count in counts]
        print(f"  {label:<32}{both:>6}{only_a:>20}{only_b:>20}{neither:>9}")
    print(f"\n  At least one of the two is right: {(hit_a | hit_b).mean():.1%}")

    for name, wins in ((name_a, hit_a & ~hit_b), (name_b, hit_b & ~hit_a)):
        print(f"\n  Only {name} found these:")
        for index in np.flatnonzero(wins)[:EXAMPLES]:
            print(f"   - [{a[index]['doc_name']}] {a[index]['question'][:130]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method_a")
    parser.add_argument("method_b")
    parser.add_argument("--inside", action="store_true", help="search only inside the correct PDF")
    args = parser.parse_args()
    setting = "inside_document" if args.inside else "all_documents"

    a, b = load_result(args.method_a, setting), load_result(args.method_b, setting)
    if [q["q_id"] for q in a] != [q["q_id"] for q in b]:
        raise ValueError("The two methods were not scored on the same questions.")

    print(f"\n=== {args.method_a} vs {args.method_b} | {setting} | {len(a)} questions ===")
    print_differences(args.method_a, args.method_b, a, b)
    print_overlap(args.method_a, args.method_b, a, b)


if __name__ == "__main__":
    main()
