# 1. What is Dimensionality Reduction?

**Dimensionality reduction** is an unsupervised *or* supervised machine-learning technique that reduces the number of
features (variables / attributes / dimensions) in a dataset **while preserving as much important information as
possible**. In simple terms, it turns a dataset with many features into a dataset with fewer features.

Example: the Digits dataset describes each image with 64 pixel values (64 dimensions). A dimensionality-reduction
method can compress each image into 2 numbers that can be plotted, while images of the same digit still land together.

## Why do we need it?

| Problem with many features | How reduction helps |
|---|---|
| **Curse of dimensionality** - data becomes sparse, distances lose meaning, models need exponentially more data | Fewer dimensions -> denser data, more meaningful distances |
| **Overfitting** - many features let a model memorise noise | Removes noisy / irrelevant / redundant features |
| **Slow training & high memory** | Fewer columns -> faster algorithms, smaller storage |
| **Multicollinearity** - correlated features destabilise linear models | Components / selected features are uncorrelated or less redundant |
| **Can't visualise > 3-D** | Project to 2-D / 3-D for plots |
| **Noise** | Low-variance directions (often noise) are dropped |

## Two families

```
Dimensionality reduction
├── Feature SELECTION   - keep a SUBSET of the ORIGINAL features   (features keep their meaning)
│     ├── Filter      (statistics)
│     ├── Wrapper     (search using a model)
│     └── Embedded    (selection inside model training)
└── Feature EXTRACTION  - build NEW features from combinations of the originals
      ├── Linear      : PCA, LDA, ICA
      └── Non-linear  : t-SNE, UMAP, Autoencoder
```

| | Feature selection | Feature extraction |
|---|---|---|
| Output | subset of original columns | new, transformed columns |
| Interpretability | high (still "alcohol", "proline") | lower ("PC1" is a mix) |
| Supervised? | filter/wrapper/embedded usually use labels | PCA, ICA, t-SNE, UMAP, AE are unsupervised; LDA is supervised |

## Applications
Image compression, noise removal, data visualisation, genomics (thousands of genes), text mining (huge vocabularies),
speech / EEG signal separation, pre-processing before clustering or classification.
