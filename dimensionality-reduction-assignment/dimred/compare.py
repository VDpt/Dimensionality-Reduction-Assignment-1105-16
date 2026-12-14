"""Compare all six extraction methods on the Digits dataset (64 -> 2 and 64 -> 10 features).

Metric: 5-fold cross-validated k-NN accuracy on the reduced data.
NOTE: for a fair test, transformers that can be fitted on training data only (PCA/LDA/ICA/Autoencoder) are put
in a Pipeline. t-SNE has no transform(), so it is fitted on all data (optimistic; for visualisation only).

    python -m dimred.compare
"""
import numpy as np
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import umap

from dimred.data import load_digits_data
from dimred.feature_extraction.autoencoder import Autoencoder
from dimred.feature_extraction.tsne import run_tsne


class _AE(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=2):
        self.n_components = n_components
    def fit(self, X, y=None):
        self.ae_ = Autoencoder(self.n_components).fit(X); return self
    def transform(self, X):
        return self.ae_.encode(X)


def main():
    X, y = load_digits_data()
    knn = KNeighborsClassifier(5)
    print(f"Digits {X.shape}: baseline (all 64 features) k-NN CV accuracy = "
          f"{cross_val_score(knn, X, y, cv=5).mean():.3f}\n")
    print(f"{'Method':<14}{'k=2':>8}{'k=9/10':>9}")
    methods = {
        "PCA": lambda k: PCA(k, random_state=0),
        "LDA": lambda k: LinearDiscriminantAnalysis(n_components=min(k, 9)),
        "ICA": lambda k: FastICA(k, whiten="unit-variance", random_state=0, max_iter=1000),
        "UMAP": lambda k: umap.UMAP(n_components=k, random_state=0),
        "Autoencoder": lambda k: _AE(k),
    }
    for name, make in methods.items():
        row = [cross_val_score(make_pipeline(make(k), KNeighborsClassifier(5)), X, y, cv=5).mean() for k in (2, 10)]
        print(f"{name:<14}{row[0]:>8.3f}{row[1]:>9.3f}")
    Z, _ = run_tsne(X)
    print(f"{'t-SNE*':<14}{cross_val_score(knn, Z, y, cv=5).mean():>8.3f}{'-':>9}   (*fitted on all data; visualisation only)")


if __name__ == "__main__":
    main()
