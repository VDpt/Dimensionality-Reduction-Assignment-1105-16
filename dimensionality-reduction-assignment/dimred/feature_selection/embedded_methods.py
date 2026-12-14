"""EMBEDDED methods: selection happens as a by-product of training the model."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


def lasso_selection(X, y, names, C=0.1):
    """L1-regularised linear classifier (Lasso-style): the L1 penalty shrinks useless coefficients to exactly 0.
    Smaller C = stronger penalty = fewer features survive."""
    m = LinearSVC(penalty="l1", dual=False, C=C, max_iter=10000, random_state=0).fit(X, y)
    importance = abs(m.coef_).max(axis=0)
    return [n for n, w in zip(names, importance) if w > 1e-6]


def random_forest_importance(X, y, names, top=5):
    """Tree ensembles measure how much each feature reduces impurity across all trees."""
    rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
    df = pd.DataFrame({"feature": names, "importance": rf.feature_importances_})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["selected"] = df.index < top
    return df
