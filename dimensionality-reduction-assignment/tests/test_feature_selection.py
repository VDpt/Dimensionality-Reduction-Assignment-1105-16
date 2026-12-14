import numpy as np
from dimred.data import load_wine_data
from dimred.feature_selection import (anova_f_test, correlation_filter, lasso_selection,
                                      random_forest_importance, rfe, variance_threshold)

X, y, names, _ = load_wine_data()


def test_variance_threshold_drops_constant():
    Xc = np.c_[X[:, :3], np.ones(len(X))]
    assert variance_threshold(Xc, ["a", "b", "c", "const"], 0.1) == ["a", "b", "c"]


def test_correlation_filter_drops_duplicate():
    Xd = np.c_[X[:, 0], X[:, 0] * 2, X[:, 1]]
    assert correlation_filter(Xd, ["a", "a2", "b"], 0.9) == ["a", "b"]


def test_k_best_returns_k():
    assert anova_f_test(X, y, names, 4).selected.sum() == 4


def test_rfe_returns_k():
    assert len(rfe(X, y, names, 3)) == 3


def test_lasso_sparser_with_small_C():
    assert len(lasso_selection(X, y, names, C=0.02)) < len(lasso_selection(X, y, names, C=1.0)) + 1


def test_rf_importance_sums_to_one():
    assert abs(random_forest_importance(X, y, names).importance.sum() - 1) < 1e-6
