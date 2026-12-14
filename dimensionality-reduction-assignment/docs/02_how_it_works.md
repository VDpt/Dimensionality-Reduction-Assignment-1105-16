# 2. How Dimensionality Reduction Works

## General idea
Real data usually does not fill the whole high-dimensional space. It lies close to a lower-dimensional structure
(a line, plane or curved **manifold**), because features are correlated and some carry little information.
Dimensionality reduction finds that structure and describes each sample by its coordinates on it.

```
 X  (n samples x d features)  --- f ---> Z  (n samples x k features),   k << d
```

## Generic pipeline
1. **Collect & clean** the data (handle missing values, outliers).
2. **Scale** features (standardise to mean 0, variance 1) - essential for PCA, LDA, t-SNE, UMAP, because
   large-unit features would otherwise dominate.
3. **Choose the approach**
   - Need interpretable original variables -> *feature selection*.
   - Need compact / decorrelated / visualisable representation -> *feature extraction*.
4. **Fit** the method on the *training* data only (avoids data leakage).
5. **Transform** train and test data to k dimensions.
6. **Choose k** - e.g. cumulative explained variance >= 95%, scree "elbow", cross-validated accuracy, or k = 2/3 for plotting.
7. **Evaluate** - downstream model accuracy, reconstruction error, neighbourhood preservation, visual inspection.

## How each family works

**Feature selection** scores features and keeps the best:
* *Filter*: statistic per feature (variance, correlation, F-test, mutual information, chi-square) - no model.
* *Wrapper*: train a model on many subsets (forward, backward, RFE) and pick the subset with best score.
* *Embedded*: regularised or tree models select features while training (Lasso/L1, random-forest importance).

**Feature extraction** learns a mapping `f`:
| Method | Mathematical idea |
|---|---|
| PCA | eigenvectors of the covariance matrix with largest eigenvalues (max variance) |
| LDA | eigenvectors of `S_W^-1 S_B` (max between-class / within-class scatter) |
| ICA | whiten, then rotate to maximise non-Gaussianity -> independent sources |
| t-SNE | match neighbour probabilities (Gaussian in high-D, Student-t in low-D) by minimising KL divergence |
| UMAP | match fuzzy k-NN graph of high-D data with a low-D layout (cross-entropy) |
| Autoencoder | neural net squeezed through a bottleneck, trained to reconstruct its input |

## Trade-offs to remember
* Information is always lost - the aim is to lose the *unimportant* part.
* Linear methods (PCA/LDA/ICA) are fast, invertible and apply to new data; non-linear methods capture curved structure but cost more.
* t-SNE/UMAP are for **visualisation / exploration**; do not over-interpret distances between clusters (especially t-SNE).
* Always compare against a baseline using all features.
