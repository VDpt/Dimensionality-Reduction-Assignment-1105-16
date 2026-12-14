"""Run every feature-selection technique on the Wine dataset and compare downstream accuracy.

    python -m dimred.feature_selection.demo
"""
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from dimred.data import load_wine_data
from dimred.feature_selection import (anova_f_test, backward_elimination, chi_square, correlation_filter,
                                      forward_selection, lasso_selection, mutual_information,
                                      random_forest_importance, rfe, variance_threshold)


def _cv(X, y, idx):
    return cross_val_score(LogisticRegression(max_iter=2000), X[:, idx], y, cv=5).mean()


def main():
    X, y, names, _ = load_wine_data()
    X_raw, _, _, _ = load_wine_data(scale=False)  # variance threshold is scale-dependent, so use raw units
    index = {n: i for i, n in enumerate(names)}
    print(f"Wine dataset: {X.shape[0]} samples x {X.shape[1]} features\n")

    selections = {
        "All features (baseline)": names,
        "Variance threshold (raw, 0.1)": variance_threshold(X_raw, names, 0.1),
        "Correlation filter (0.8)": correlation_filter(X, names, 0.8),
        "ANOVA F-test (k=5)": anova_f_test(X, y, names, 5).query("selected").feature.tolist(),
        "Mutual information (k=5)": mutual_information(X, y, names, 5).query("selected").feature.tolist(),
        "Chi-square (k=5)": chi_square(X, y, names, 5).query("selected").feature.tolist(),
        "RFE (k=5)": rfe(X, y, names, 5),
        "Forward selection (k=5)": forward_selection(X, y, names, 5),
        "Backward elimination (k=5)": backward_elimination(X, y, names, 5),
        "Lasso / L1 (C=0.1)": lasso_selection(X, y, names),
        "Random forest (top 5)": random_forest_importance(X, y, names, 5).query("selected").feature.tolist(),
    }
    print(f"{'Method':<30}{'#feat':>6}{'CV acc':>9}   Selected features")
    print("-" * 100)
    for method, feats in selections.items():
        acc = _cv(X, y, [index[f] for f in feats])
        shown = ", ".join(feats) if len(feats) < len(names) else "(all)"
        print(f"{method:<30}{len(feats):>6}{acc:>9.3f}   {shown}")


if __name__ == "__main__":
    main()
