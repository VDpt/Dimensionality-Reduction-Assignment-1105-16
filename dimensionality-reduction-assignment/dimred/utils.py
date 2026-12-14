"""Plot / output helpers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_fig(fig, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure -> {path.relative_to(RESULTS_DIR.parent)}")
    return path


def scatter_2d(Z, y, title, name, xlabel="Component 1", ylabel="Component 2"):
    """Scatter a 2-D embedding coloured by class label (discrete legend) and save it."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(sorted(set(y))):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], color=plt.cm.tab10(i % 10), s=14, alpha=0.8, label=str(c))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(title="class", fontsize=7, markerscale=1.3, loc="center left", bbox_to_anchor=(1, 0.5))
    return save_fig(fig, name)
