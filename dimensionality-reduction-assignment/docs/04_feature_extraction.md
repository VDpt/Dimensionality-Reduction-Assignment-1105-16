# 4. Feature Extraction Algorithms

Feature extraction **creates new features** by transforming / combining the originals. For each algorithm:
**what it is -> how it works -> python demonstration**. Each module is runnable on its own
(`python -m dimred.feature_extraction.<name>`) and saves a figure into [`results/`](../results).

| | Algorithm | Type | Preserves | Dataset | Code |
|---|---|---|---|---|---|
| A | PCA | linear, unsupervised | maximum variance | Wine | [`pca.py`](../dimred/feature_extraction/pca.py) |
| B | LDA | linear, supervised | class separation | Wine | [`lda.py`](../dimred/feature_extraction/lda.py) |
| C | t-SNE | non-linear, unsupervised | local similarities | Digits | [`tsne.py`](../dimred/feature_extraction/tsne.py) |
| D | UMAP | non-linear, unsupervised | local + some global structure | Digits | [`umap_reduction.py`](../dimred/feature_extraction/umap_reduction.py) |
| E | Autoencoder | non-linear, neural net | compressed representation | Digits | [`autoencoder.py`](../dimred/feature_extraction/autoencoder.py) |
| F | ICA | linear, unsupervised | statistically independent components | synthetic signals | [`ica.py`](../dimred/feature_extraction/ica.py) |

---
## A. PCA - preserves maximum variance
**What.** Finds new orthogonal axes (principal components, PCs). PC1 points where the data varies most, PC2 is the
next most variable direction orthogonal to PC1, etc. Keeping the first k PCs keeps the most variance.

**How.**
1. Standardise data; centre it.
2. Covariance matrix `C = XᵀX / (n-1)`.
3. Eigen-decompose: `C v = λ v`. Eigenvalue λ = variance along eigenvector v.
4. Sort by λ, keep top-k eigenvectors `W` (d×k).
5. Project: `Z = X W`. Explained variance ratio = `λᵢ / Σλ`.

**Python.**
```python
from sklearn.decomposition import PCA
from dimred.data import load_wine_data
X, y, names, _ = load_wine_data()          # standardised
pca = PCA(n_components=2).fit(X)
Z = pca.transform(X)                        # (178, 2)
print(pca.explained_variance_ratio_)        # [0.362 0.192]
```
The module also has `pca_from_scratch()` (NumPy eigen-decomposition) that matches sklearn exactly.
**Result:** 2 PCs keep 55 % of variance; 10 of 13 PCs are needed for 95 %. Figures: `results/pca_scatter.png`, `results/pca_scree.png`.

---
## B. LDA - maximises class separation
**What.** Supervised linear method. Unlike PCA it uses the labels: it finds axes where classes are far apart
and each class is tightly clustered. At most `n_classes - 1` components.

**How.**
1. Class means `μc` and overall mean `μ`.
2. Within-class scatter `S_W = Σc Σ(x-μc)(x-μc)ᵀ`; between-class scatter `S_B = Σc nc (μc-μ)(μc-μ)ᵀ`.
3. Solve `S_W⁻¹ S_B v = λ v`; keep top eigenvectors (maximise `vᵀS_B v / vᵀS_W v`).
4. Project `Z = X W`.

**Python.**
```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
lda = LinearDiscriminantAnalysis(n_components=2)
Z = lda.fit_transform(X, y)                 # needs labels y
```
**Result:** the 3 wine classes become three clearly separated clusters on 2 axes (`results/lda_scatter.png`).

---
## C. t-SNE - preserves local similarities (visualisation)
**What.** Non-linear method that places similar points close together in 2-D/3-D. Excellent for seeing cluster structure.

**How.**
1. For each point, convert distances to neighbours into probabilities `p(j|i)` with a Gaussian whose width is set by **perplexity** (≈ effective number of neighbours, typically 5-50).
2. In low-D define similar probabilities `q_ij` with a heavy-tailed **Student-t** distribution (prevents the "crowding problem").
3. Minimise `KL(P‖Q)` by gradient descent.

**Python.**
```python
from sklearn.manifold import TSNE
Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_digits)  # (1797, 2)
```
**Cautions.** Stochastic (set `random_state`), slow on big data, no `transform()` for new points, global distances and
cluster sizes are not meaningful. **Result:** ten digit clusters (`results/tsne_scatter.png`).

---
## D. UMAP - preserves local structure and some global structure
**What.** Non-linear manifold method like t-SNE but faster, scalable, keeps more of the global layout, and
supports `transform()` on new data. Can be used for general preprocessing, not just plotting.

**How.**
1. Build a weighted k-nearest-neighbour graph (`n_neighbors`) - a fuzzy topological representation of the data.
2. Initialise a low-D layout (spectral embedding).
3. Optimise the layout so its graph matches the high-D graph (cross-entropy), pulling neighbours together and pushing others apart; `min_dist` controls how tightly points pack.

**Python.**
```python
import umap
reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0)
Z = reducer.fit_transform(X_digits)
Z_new = reducer.transform(X_digits[:5])     # works on new data
```
**Result:** compact, well-separated digit clusters (`results/umap_scatter.png`); k-NN accuracy on just 2 UMAP dims is 0.92.

---
## E. Autoencoder - learns compressed representations with a neural network
**What.** A neural network trained to copy its input to its output through a narrow **bottleneck**. The bottleneck
activations are the compressed (reduced) features. With linear layers it behaves like PCA; with non-linear
activations it learns curved manifolds.

**How.**
```
input(64) -> encoder (hidden 32, tanh) -> code (k) -> decoder (hidden 32) -> output(64)
loss = mean((x - x_reconstructed)²)  minimised by back-propagation
```
After training, use only the encoder to get `Z`.

**Python (repo version, scikit-learn only).**
```python
from dimred.feature_extraction import Autoencoder
ae = Autoencoder(n_components=2).fit(X_digits)
Z = ae.encode(X_digits)                    # (1797, 2) compressed codes
X_hat = ae.reconstruct(X_digits)           # reconstruction
```
**Equivalent PyTorch sketch** (optional, for deeper work):
```python
import torch, torch.nn as nn
enc = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 2))
dec = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 64))
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-3)
Xt = torch.tensor(X_digits, dtype=torch.float32)
for epoch in range(300):
    loss = nn.functional.mse_loss(dec(enc(Xt)), Xt)
    opt.zero_grad(); loss.backward(); opt.step()
Z = enc(Xt).detach().numpy()
```
**Result:** reconstruction MSE 0.53 vs data variance 0.95 using only 2 numbers per image (`results/autoencoder_scatter.png`).
Variants: denoising, sparse, variational autoencoders.

---
## F. ICA - separates statistically independent components
**What.** Assumes observed data are **linear mixtures of independent, non-Gaussian sources** and recovers those
sources - the "cocktail-party problem" (separate voices from several microphones). PCA gives *uncorrelated*
components; ICA gives *independent* ones (a stronger condition).

**How.**
1. Model: `X = S Aᵀ` (A = unknown mixing matrix, S = independent sources).
2. **Whiten** the data (centre + PCA scaling) so it has identity covariance.
3. Find the rotation `W` that makes the outputs as **non-Gaussian** as possible (FastICA maximises negentropy / kurtosis; by the central limit theorem mixtures are more Gaussian than sources).
4. Recovered sources `Ŝ = X W`. (Order and sign/scale are arbitrary.)

**Python.**
```python
from sklearn.decomposition import FastICA
ica = FastICA(n_components=3, whiten="unit-variance", random_state=0)
S_hat = ica.fit_transform(X_mixed)         # recovered sources
```
**Demonstration:** a sine, a square wave and a sawtooth are mixed into 3 "microphone" signals; FastICA recovers all
three (|correlation| with truth = 1.00, 1.00, 1.00) - `results/ica_signals.png`.

---
## Comparison on Digits (64 features -> k), 5-fold CV k-NN accuracy
Baseline with all 64 features: **0.944**. (`python -m dimred.compare`, output in `results/comparison_output.txt`)

| Method | k = 2 | k = 10 (LDA: 9) |
|---|---|---|
| PCA | 0.514 | 0.888 |
| LDA | 0.622 | 0.931 |
| ICA | 0.433 | 0.848 |
| UMAP | 0.924 | 0.937 |
| Autoencoder | 0.613 | 0.889 |
| t-SNE* | 0.954 | - |

\*t-SNE cannot transform new data, so it was fitted on all data (optimistic; use for visualisation only).

## When to use which
| Need | Use |
|---|---|
| Fast, linear, decorrelate / compress / denoise | **PCA** |
| Labelled data, better classification features | **LDA** |
| 2-D plot of clusters | **t-SNE** or **UMAP** |
| Non-linear reduction that applies to new data, larger datasets | **UMAP** or **Autoencoder** |
| Separate mixed signals (audio, EEG) | **ICA** |
