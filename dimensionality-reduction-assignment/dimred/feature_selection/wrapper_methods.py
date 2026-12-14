"""WRAPPER methods: search feature subsets by repeatedly training a model.

More accurate than filters (they see feature interactions) but more expensive.
"""
from sklearn.feature_selection import RFE, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression


def _model():
    return LogisticRegression(max_iter=2000)


def rfe(X, y, names, k=5):
    """Recursive Feature Elimination: fit, drop the weakest feature (smallest |coef|), repeat until k remain."""
    sel = RFE(_model(), n_features_to_select=k).fit(X, y)
    return [n for n, keep in zip(names, sel.support_) if keep]


def _sfs(X, y, names, k, direction):
    sel = SequentialFeatureSelector(_model(), n_features_to_select=k, direction=direction, cv=5).fit(X, y)
    return [n for n, keep in zip(names, sel.get_support()) if keep]


def forward_selection(X, y, names, k=5):
    """Start empty; add the feature that most improves cross-validated score, until k chosen."""
    return _sfs(X, y, names, k, "forward")


def backward_elimination(X, y, names, k=5):
    """Start with all features; remove the one whose removal hurts CV score least, until k remain."""
    return _sfs(X, y, names, k, "backward")
