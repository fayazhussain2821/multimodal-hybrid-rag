"""Step 20: the graphs for the README, made from our saved results.

    uv run --with matplotlib charts.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

IMAGES = Path("docs/images")
SETS = {"First 10 PDFs": Path("results"), "10 new PDFs": Path("results_new")}
BLUE, GRAY, INK, SOFT = "#257de0", "#b9c0c8", "#191919", "#666666"

METHODS = {
    "bm25": "BM25 (words)",
    "bge_m3": "BGE-M3 (meaning)",
    "rrf": "BM25 + BGE-M3",
    "rrf_rerank": "BM25 + BGE-M3, reranked",
    "colqwen2": "ColQwen2 (page pictures)",
    "bm25_image_fair": "BM25 + ColQwen2 (final)",
}
SETUPS = {
    "no_pages": "No pages",
    "page_text": "Text of the 5 pages",
    "page_images": "Pictures of the 5 pages (final)",
    "gold_images": "Only the correct pages",
}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def search_score(folder, method):
    return read(folder / f"{method}_all_documents.json")["overall"]["hit@5"]


def answer_score(folder, setup):
    rows = read(folder / "answers_Qwen2.5-VL-3B-Instruct.json")
    scores = [r["checks"]["numbers"] for r in rows if r["setup"] == setup]
    scores = [score for score in scores if score is not None]  # some answers have no numbers
    return sum(scores) / len(scores)


def save(figure, name):
    figure.savefig(IMAGES / name, dpi=200, facecolor="white", bbox_inches="tight")
    print("Saved:", IMAGES / name)


def clean(axis):
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.tick_params(length=0, colors=SOFT)


def bar_chart(title, labels, score, final, name):
    """One row of bars per method, side by side for both PDF sets. The final system is blue."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 0.45 * len(labels) + 1.1), sharey=True)
    for axis, (set_name, folder) in zip(axes, SETS.items(), strict=True):
        values = [score(folder, key) for key in labels]
        colors = [BLUE if key == final else GRAY for key in labels]
        axis.barh(list(labels.values()), values, color=colors, height=0.62)
        for row, value in enumerate(values):
            axis.text(value + 0.015, row, f"{value:.1%}", va="center")
        axis.set_xlim(0, 1.15)
        axis.set_xticks([])
        axis.set_title(set_name, loc="left", fontsize=11, color=SOFT)
        clean(axis)
        axis.tick_params(axis="y", labelcolor=INK)
        print(f"  {set_name}:", {key: f"{value:.1%}" for key, value in zip(labels, values, strict=True)})
    axes[0].invert_yaxis()  # the first method at the top; both plots share this axis
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    figure.tight_layout()
    save(figure, name)


def speed_chart():
    sizes = read(Path("results/qdrant_speed.json"))["page_areas"]
    vectors = [size["vectors"] for size in sizes]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    lines = [("exact", "Compare every vector", "#f47230"), ("hnsw 128", "HNSW (ef 128)", BLUE)]
    for search, label, color in lines:
        times = [size["searches"][search]["median_ms"] for size in sizes]
        found = sizes[-1]["searches"][search]["recall@10"]
        axis.plot(vectors, times, color=color, linewidth=2, marker="o", markersize=7)
        axis.annotate(
            f"{label}\n{times[-1]:.2f} ms, finds {found:.1%}",
            (vectors[-1], times[-1]),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
        )
    axis.set_ylim(0, 7.5)
    axis.set_xticks(vectors, [f"{size:,}" for size in vectors])
    axis.set_xlabel("Vectors in the collection", color=SOFT)
    axis.set_ylabel("Qdrant's time per search (ms)", color=SOFT)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    clean(axis)
    figure.suptitle("HNSW stays fast when the data grows", x=0.01, ha="left", fontsize=14, fontweight="bold")
    save(figure, "graph_qdrant.png")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    bar_chart(
        "Search: how often is a correct page in the top 5?",
        METHODS,
        search_score,
        "bm25_image_fair",
        "graph_search.png",
    )
    bar_chart(
        "Answers: which share of the correct numbers does the model find?",
        SETUPS,
        answer_score,
        "page_images",
        "graph_answers.png",
    )
    speed_chart()
