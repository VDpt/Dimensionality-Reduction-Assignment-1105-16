# Dimensionality Reduction - Individual Assignment

**Course:** Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
**Student:** _<kalid mohammed / 1105/16>_ &nbsp;|&nbsp; Wollo University, Kombolcha Institute of Technology, Software Engineering Dept.

This repository answers the assignment questions:

| # | Assignment question | Where it is answered |
|---|---|---|
| 1 | What is Dimensionality Reduction | [`docs/01_what_is_dimensionality_reduction.md`](docs/01_what_is_dimensionality_reduction.md) |
| 2 | How it works | [`docs/02_how_it_works.md`](docs/02_how_it_works.md) |
| 3 | Feature Selection techniques with examples | [`docs/03_feature_selection.md`](docs/03_feature_selection.md) + code in [`dimred/feature_selection/`](dimred/feature_selection) |
| 4 | Feature Extraction algorithms (what / how / python demo): PCA, LDA, t-SNE, UMAP, Autoencoder, ICA | [`docs/04_feature_extraction.md`](docs/04_feature_extraction.md) + code in [`dimred/feature_extraction/`](dimred/feature_extraction) |

## Project structure
```
dimensionality-reduction-assignment/
├── README.md
├── requirements.txt
├── main.py                         # runs every demo
├── dimred/
│   ├── data.py                     # dataset loaders (Wine, Digits)
│   ├── utils.py                    # plotting / saving helpers
│   ├── compare.py                  # compares all extraction methods
│   ├── feature_selection/
│   │   ├── filter_methods.py       # variance, correlation, ANOVA, mutual info, chi-square
│   │   ├── wrapper_methods.py      # RFE, forward, backward
│   │   ├── embedded_methods.py     # Lasso (L1), random-forest importance
│   │   └── demo.py
│   └── feature_extraction/
│       ├── pca.py   lda.py   tsne.py   umap_reduction.py   autoencoder.py   ica.py
├── docs/                           # written answers (questions 1-4)
├── tests/                          # pytest unit tests
└── results/                        # generated figures + console outputs
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                  # everything (figures saved to results/)
python -m dimred.feature_selection.demo         # question 3 only
python -m dimred.feature_extraction.pca         # one algorithm (pca, lda, tsne, umap_reduction, autoencoder, ica)
python -m dimred.compare                        # comparison table
pytest -q                                       # tests
```
Requires Python 3.9+. No GPU or deep-learning framework needed (the autoencoder uses scikit-learn; a PyTorch version is in the docs).

## Key results
* **Feature selection (Wine, 13 features):** 5 selected features keep 96-98 % CV accuracy vs 98.9 % with all 13.
* **PCA:** 2 components keep 55 % of variance; 10 needed for 95 %. **LDA** separates the 3 wine classes on 2 axes.
* **Digits (64 features):** t-SNE / UMAP produce clean 10-cluster maps; UMAP in just 2 dims reaches 92 % k-NN accuracy (baseline 94 %).
* **ICA** perfectly recovers three mixed source signals (correlation 1.00).

## Sample figures
| PCA | LDA | t-SNE |
|---|---|---|
| ![pca](results/pca_scatter.png) | ![lda](results/lda_scatter.png) | ![tsne](results/tsne_scatter.png) |

| UMAP | Autoencoder | ICA |
|---|---|---|
| ![umap](results/umap_scatter.png) | ![ae](results/autoencoder_scatter.png) | ![ica](results/ica_signals.png) |
