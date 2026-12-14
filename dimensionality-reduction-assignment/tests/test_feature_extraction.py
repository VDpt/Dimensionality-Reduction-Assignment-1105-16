import numpy as np
from dimred.data import load_digits_data, load_wine_data
from dimred.feature_extraction import run_autoencoder, run_ica, run_lda, run_pca, run_tsne, run_umap
from dimred.feature_extraction.pca import pca_from_scratch
from dimred.feature_extraction.ica import make_mixed_signals

Xw, yw, _, _ = load_wine_data()
Xd, yd = load_digits_data(n_samples=300)


def test_pca_shape_and_scratch_matches():
    Z, p = run_pca(Xw, 2)
    assert Z.shape == (178, 2)
    _, ratio = pca_from_scratch(Xw, 2)
    assert np.allclose(ratio, p.explained_variance_ratio_)


def test_lda_max_components():
    Z, _ = run_lda(Xw, yw, 2)
    assert Z.shape == (178, 2)


def test_tsne_shape():
    assert run_tsne(Xd, perplexity=20)[0].shape == (300, 2)


def test_umap_shape_and_transform():
    Z, r = run_umap(Xd, n_neighbors=10)
    assert Z.shape == (300, 2) and r.transform(Xd[:3]).shape == (3, 2)


def test_autoencoder_shape_and_reconstruction():
    Z, ae = run_autoencoder(Xd, 2)
    assert Z.shape == (300, 2)
    assert np.mean((Xd - ae.reconstruct(Xd)) ** 2) < Xd.var()


def test_ica_recovers_sources():
    _, S, X = make_mixed_signals()
    S_hat, _ = run_ica(X, 3)
    corr = np.abs(np.corrcoef(S.T, S_hat.T)[:3, 3:])
    assert (corr.max(axis=1) > 0.95).all()
