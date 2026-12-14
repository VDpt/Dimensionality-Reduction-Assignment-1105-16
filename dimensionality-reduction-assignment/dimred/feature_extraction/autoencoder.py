"""E. Autoencoder: learns COMPRESSED REPRESENTATIONS using a neural network.

What: non-linear, unsupervised. A network with a narrow "bottleneck" layer is trained to reproduce its input.
How:  encoder (64 -> 32 -> k) compresses; decoder (k -> 32 -> 64) reconstructs;
      loss = mean squared reconstruction error. After training, the bottleneck activations ARE the reduced features.
      With linear activations it is equivalent to PCA; with ReLU/tanh it can learn curved manifolds.

Implemented on scikit-learn's MLPRegressor (input == target) so no deep-learning framework is required.
A PyTorch version is shown in docs/04_feature_extraction.md.

    python -m dimred.feature_extraction.autoencoder
"""
import numpy as np
from sklearn.neural_network import MLPRegressor

from dimred.data import load_digits_data
from dimred.utils import scatter_2d


class Autoencoder:
    def __init__(self, n_components=2, hidden=32, max_iter=500, random_state=0):
        self.n_components = n_components
        self.model = MLPRegressor(hidden_layer_sizes=(hidden, n_components, hidden), activation="tanh",
                                  max_iter=max_iter, random_state=random_state)

    def fit(self, X):
        self.model.fit(X, X)  # target = input
        return self

    def encode(self, X):
        """Forward pass through encoder half only (input -> hidden -> bottleneck)."""
        h = np.asarray(X)
        for W, b in list(zip(self.model.coefs_, self.model.intercepts_))[:2]:
            h = np.tanh(h @ W + b)
        return h

    def reconstruct(self, X):
        return self.model.predict(X)

    def fit_transform(self, X):
        return self.fit(X).encode(X)


def run_autoencoder(X, n_components=2):
    ae = Autoencoder(n_components)
    return ae.fit_transform(X), ae


def main():
    print("== Autoencoder ==")
    X, y = load_digits_data()
    Z, ae = run_autoencoder(X, 2)
    mse = np.mean((X - ae.reconstruct(X)) ** 2)
    print(f"  shape {X.shape} -> {Z.shape}; reconstruction MSE = {mse:.3f} (variance of data = {X.var():.3f})")
    scatter_2d(Z, y, "Autoencoder bottleneck of Digits (2-D code)", "autoencoder_scatter.png", "code 1", "code 2")


if __name__ == "__main__":
    main()
