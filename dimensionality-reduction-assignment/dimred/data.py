"""Dataset loading helpers shared by every demo."""
from sklearn.datasets import load_digits, load_wine
from sklearn.preprocessing import StandardScaler


def load_wine_data(scale=True):
    """Wine: 178 samples, 13 numeric features, 3 classes. Good for feature selection / PCA / LDA."""
    d = load_wine()
    X = StandardScaler().fit_transform(d.data) if scale else d.data
    return X, d.target, list(d.feature_names), list(d.target_names)


def load_digits_data(n_samples=None, scale=True):
    """Digits: 1797 samples, 64 pixel features (8x8 images), 10 classes. Good for visualisation methods."""
    d = load_digits()
    X, y = d.data, d.target
    if n_samples:
        X, y = X[:n_samples], y[:n_samples]
    if scale:
        X = StandardScaler().fit_transform(X)
    return X, y
