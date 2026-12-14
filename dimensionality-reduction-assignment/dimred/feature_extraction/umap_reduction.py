"""D. UMAP - Uniform Manifold Approximation and Projection: preserves LOCAL structure and SOME GLOBAL structure.

What: non-linear, unsupervised (can be supervised). Faster than t-SNE, has .transform() for new data.
How:  build a weighted k-nearest-neighbour graph (fuzzy topological representation) in high-D;
      optimise a low-D layout whose graph is as similar as possible (cross-entropy).
Key params: n_neighbors (local vs global), min_dist (how tightly points pack).

    python -m dimred.feature_extraction.umap_reduction
(File is not named umap.py, to avoid shadowing the `umap` library.)
"""
import umap

from dimred.data import load_digits_data
from dimred.utils import scatter_2d


def run_umap(X, n_components=2, n_neighbors=15, min_dist=0.1, random_state=0):
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
                        random_state=random_state)
    return reducer.fit_transform(X), reducer


def main():
    print("== UMAP ==")
    X, y = load_digits_data()
    Z, reducer = run_umap(X)
    print(f"  shape {X.shape} -> {Z.shape}")
    Z_new = reducer.transform(X[:5])
    print(f"  UMAP can embed new samples via transform(): {Z_new.shape}")
    scatter_2d(Z, y, "UMAP of Digits (n_neighbors=15, min_dist=0.1)", "umap_scatter.png", "UMAP 1", "UMAP 2")


if __name__ == "__main__":
    main()
