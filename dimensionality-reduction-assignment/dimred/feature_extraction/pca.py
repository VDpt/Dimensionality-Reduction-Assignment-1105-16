"""A. PCA - Principal Component Analysis: preserves MAXIMUM VARIANCE.

What: linear, unsupervised. Finds orthogonal directions (principal components) along which the data varies most.
How:  standardise -> covariance matrix -> eigen-decomposition -> keep top-k eigenvectors -> project.
      (sklearn uses SVD, which is equivalent and more stable.)

    python -m dimred.feature_extraction.pca
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from dimred.data import load_wine_data
from dimred.utils import save_fig, scatter_2d


def pca_from_scratch(X, k):
    """Textbook NumPy implementation, to show the maths. Returns projected data and explained-variance ratio."""
    Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)              # eigh: symmetric matrix, ascending order
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return Xc @ vecs[:, :k], vals[:k] / vals.sum()


def run_pca(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=0)
    return pca.fit_transform(X), pca


def main():
    print("== PCA ==")
    X, y, names, _ = load_wine_data()
    Z, pca = run_pca(X, 2)
    print(f"  shape {X.shape} -> {Z.shape}; explained variance ratio = {pca.explained_variance_ratio_.round(3)}")

    Z_scratch, ratio = pca_from_scratch(X, 2)
    print(f"  from-scratch ratio = {ratio.round(3)} (matches sklearn: {np.allclose(ratio, pca.explained_variance_ratio_)})")

    full = PCA().fit(X)
    cum = np.cumsum(full.explained_variance_ratio_)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"  components needed for 95% variance: {k95} of {X.shape[1]}")

    scatter_2d(Z, y, "PCA of Wine (2 components)", "pca_scatter.png",
               f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(cum) + 1), full.explained_variance_ratio_, label="individual")
    ax.step(range(1, len(cum) + 1), cum, where="mid", color="C1", label="cumulative")
    ax.axhline(0.95, ls="--", color="gray")
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio", title="PCA scree plot")
    ax.legend()
    save_fig(fig, "pca_scree.png")


if __name__ == "__main__":
    main()
