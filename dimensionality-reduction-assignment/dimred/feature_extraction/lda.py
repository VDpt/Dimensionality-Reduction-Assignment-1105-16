"""B. LDA - Linear Discriminant Analysis: MAXIMISES CLASS SEPARATION.

What: linear, SUPERVISED. Finds axes that maximise between-class variance relative to within-class variance.
How:  compute class means, within-class scatter S_W and between-class scatter S_B ->
      solve eigenproblem of S_W^-1 S_B -> project on top eigenvectors.
Limit: at most (n_classes - 1) components.

    python -m dimred.feature_extraction.lda
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from dimred.data import load_wine_data
from dimred.utils import scatter_2d


def run_lda(X, y, n_components=2):
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    return lda.fit_transform(X, y), lda


def main():
    print("== LDA ==")
    X, y, _, _ = load_wine_data()
    Z, lda = run_lda(X, y, 2)  # wine has 3 classes -> max 2 components
    print(f"  shape {X.shape} -> {Z.shape}; explained variance ratio = {lda.explained_variance_ratio_.round(3)}")
    scatter_2d(Z, y, "LDA of Wine (2 components)", "lda_scatter.png", "LD1", "LD2")


if __name__ == "__main__":
    main()
