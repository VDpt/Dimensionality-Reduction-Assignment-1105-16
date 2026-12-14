"""C. t-SNE - t-distributed Stochastic Neighbour Embedding: preserves LOCAL SIMILARITIES for visualisation.

What: non-linear, unsupervised, used almost only for 2-D/3-D visualisation.
How:  convert high-D distances to neighbour probabilities (Gaussian, controlled by `perplexity`);
      in low-D use a heavy-tailed Student-t distribution; minimise KL divergence between the two by gradient descent.
Notes: no .transform() for new data; distances between clusters and cluster sizes are NOT meaningful.

    python -m dimred.feature_extraction.tsne
"""
from sklearn.manifold import TSNE

from dimred.data import load_digits_data
from dimred.utils import scatter_2d


def run_tsne(X, n_components=2, perplexity=30, random_state=0):
    tsne = TSNE(n_components=n_components, perplexity=perplexity, init="pca", random_state=random_state)
    return tsne.fit_transform(X), tsne


def main():
    print("== t-SNE ==")
    X, y = load_digits_data()
    Z, tsne = run_tsne(X)
    print(f"  shape {X.shape} -> {Z.shape}; final KL divergence = {tsne.kl_divergence_:.3f}")
    scatter_2d(Z, y, "t-SNE of Digits (perplexity=30)", "tsne_scatter.png", "t-SNE 1", "t-SNE 2")


if __name__ == "__main__":
    main()
