"""All saved results in one table per setting, the best hit@5 first.

This only reads the files in results/. It needs no model and no Qdrant.

    uv run leaderboard.py
"""

import json

from utils.pdf_sets import RESULTS_DIR, SCANNED_PDFS


def load_reports(setting):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(RESULTS_DIR.glob(f"*_{setting}.json"))
    ]


def main():
    for setting in ("all_documents", "inside_document"):
        reports = load_reports(setting)
        reports.sort(key=lambda r: (r["overall"]["hit@5"], r["overall"]["hit@1"]), reverse=True)

        print(f"\n=== {setting} ===")
        metrics = list(reports[0]["overall"])
        print(f"  {'method':<20}" + "".join(f"{m:>10}" for m in metrics) + f"{'readable':>12}{'scanned':>10}")
        for report in reports:
            # Questions with a correct page in the top 5, for PDFs with and without text
            hits = {True: [], False: []}
            for q in report["questions"]:
                hits[q["doc_name"] in SCANNED_PDFS].append(int(q["scores"]["hit@5"]))
            readable, scanned = [f"{sum(h)}/{len(h)}" for h in (hits[False], hits[True])]
            values = "".join(f"{report['overall'][m]:>10.1%}" for m in metrics)
            print(f"  {report['method']:<20}{values}{readable:>12}{scanned:>10}")


if __name__ == "__main__":
    main()
