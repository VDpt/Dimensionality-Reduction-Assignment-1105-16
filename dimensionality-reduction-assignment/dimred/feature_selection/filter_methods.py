"""FILTER methods: score each feature with a statistic, independent of any model.

Fast and model-agnostic, but they ignore feature interactions.
Every function takes X (n_samples, n_features) and names (feature names) and
returns a list of selected feature names (or a ranked DataFrame for scoring methods).
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import (SelectKBest, VarianceThreshold, chi2, f_classif,
                                       mutual_info_classif)
from sklearn.preprocessing import MinMaxScaler


def variance_threshold(X, names, threshold=0.1):
    """Drop features whose variance is below `threshold` (near-constant features carry no information)."""
    sel = VarianceThreshold(threshold).fit(X)
    return [n for n, keep in zip(names, sel.get_support()) if keep]


def correlation_filter(X, names, threshold=0.8):
    """Drop one of every pair of features with |Pearson r| > threshold (removes redundancy)."""
    corr = pd.DataFrame(X, columns=names).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = {c for c in upper.columns if (upper[c] > threshold).any()}
    return [n for n in names if n not in drop]


def _rank(score_fn, X, y, names, k):
    sel = SelectKBest(score_fn, k=k).fit(X, y)
    df = pd.DataFrame({"feature": names, "score": sel.scores_, "selected": sel.get_support()})
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def anova_f_test(X, y, names, k=5):
    """ANOVA F-test: how much does the feature mean differ between classes relative to within-class spread."""
    return _rank(f_classif, X, y, names, k)


def mutual_information(X, y, names, k=5):
    """Mutual information: captures any (also non-linear) dependency between feature and class."""
    return _rank(lambda a, b: mutual_info_classif(a, b, random_state=0), X, y, names, k)


def chi_square(X, y, names, k=5):
    """Chi-square test: needs non-negative features, so we min-max scale first."""
    return _rank(chi2, MinMaxScaler().fit_transform(X), y, names, k)
