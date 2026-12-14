"""F. ICA - Independent Component Analysis: SEPARATES STATISTICALLY INDEPENDENT COMPONENTS.

What: linear, unsupervised. Assumes observed signals are linear mixtures of independent, non-Gaussian sources
      and recovers those sources ("cocktail party problem").
How:  whiten the data (PCA) -> rotate to maximise non-Gaussianity (FastICA uses negentropy / kurtosis) -> sources.
Difference from PCA: PCA finds uncorrelated directions of max variance; ICA finds *independent* ones.

    python -m dimred.feature_extraction.ica
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA

from dimred.utils import save_fig


def run_ica(X, n_components=2, random_state=0):
    ica = FastICA(n_components=n_components, whiten="unit-variance", random_state=random_state, max_iter=1000)
    return ica.fit_transform(X), ica


def make_mixed_signals(n=4000, seed=0):
    """Three independent sources mixed by a random matrix -> 3 'microphone' recordings."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 40, n)
    S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), ((t * 0.8) % 1) * 2 - 1]  # sine, square, sawtooth
    S += 0.05 * rng.standard_normal(S.shape)
    A = rng.uniform(0.5, 1.5, (3, 3))
    return t, S, S @ A.T


def main():
    print("== ICA ==")
    t, S, X = make_mixed_signals()
    S_ica, _ = run_ica(X, 3)
    # How well was each true source recovered? (|correlation| with best-matching component)
    corr = np.abs(np.corrcoef(S.T, S_ica.T)[:3, 3:])
    print(f"  best |correlation| of each true source with a recovered component: {corr.max(axis=1).round(3)}")

    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for ax, data, title in zip(axes, (S, X, S_ica), ("True sources", "Observed mixtures", "ICA recovered sources")):
        ax.plot(t[:500], data[:500]); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save_fig(fig, "ica_signals.png")


if __name__ == "__main__":
    main()
