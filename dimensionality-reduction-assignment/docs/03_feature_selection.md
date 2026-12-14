# 3. Feature Selection Techniques (with examples)

Goal: keep only the **most relevant original features**, drop irrelevant and redundant ones.
All examples use the **Wine dataset** (178 samples, 13 chemical features, 3 wine classes).
Code: [`dimred/feature_selection/`](../dimred/feature_selection) - run `python -m dimred.feature_selection.demo`.

## A. Filter methods  (`filter_methods.py`)
Score every feature with a statistic **independent of any model**. Fast, scalable; ignore feature interactions.

| Technique | Idea | Example |
|---|---|---|
| **Variance threshold** | Drop near-constant features (little information) | `variance_threshold(X_raw, names, 0.1)` removes `ash`, `nonflavanoid_phenols`, `hue` (variance < 0.1) -> 10 features |
| **Correlation filter** | If two features have \|r\| > 0.8, keep one (redundant) | `flavanoids` ~ `total_phenols` (r = 0.86) -> one is dropped -> 12 features |
| **ANOVA F-test** | Ratio of between-class to within-class variance of the feature | top 5: flavanoids, proline, OD280, alcohol, color_intensity |
| **Mutual information** | Any (also non-linear) dependency between feature and class | top 5: same set (flavanoids, proline, color_intensity, OD280, alcohol) |
| **Chi-square** | Dependence of non-negative feature on class (we min-max scale first) | top 5: proline, OD280, flavanoids, color_intensity, alcohol |

## B. Wrapper methods  (`wrapper_methods.py`)
Treat selection as a **search problem**; evaluate subsets by training a model (here logistic regression).
Accurate and interaction-aware, but expensive (many model fits).

| Technique | Idea | Wine result (k = 5) |
|---|---|---|
| **Forward selection** | Start empty, add the feature that improves CV score most | alcohol, flavanoids, hue, OD280, proline |
| **Backward elimination** | Start with all, remove the least useful repeatedly | alcohol, ash, hue, OD280, proline |
| **RFE** (recursive feature elimination) | Fit, drop smallest \|coefficient\|, repeat | alcohol, flavanoids, color_intensity, hue, proline |

## C. Embedded methods  (`embedded_methods.py`)
Selection is **built into model training**. Cheaper than wrappers, model-specific.

| Technique | Idea | Wine result |
|---|---|---|
| **Lasso / L1 regularisation** | L1 penalty drives weak coefficients to exactly 0 | 10 features kept at C = 0.1 (smaller C -> fewer) |
| **Random-forest importance** | Total impurity decrease contributed by each feature | top 5: proline, flavanoids, color_intensity, OD280, alcohol |

## Results on Wine (5-fold CV accuracy, logistic regression)
Exact output: [`results/feature_selection_output.txt`](../results/feature_selection_output.txt)

| Method | # features | CV accuracy |
|---|---|---|
| All features | 13 | 0.989 |
| Variance threshold | 10 | 0.967 |
| Correlation filter | 12 | 0.989 |
| ANOVA F-test | 5 | 0.961 |
| Mutual information | 5 | 0.961 |
| Chi-square | 5 | 0.961 |
| RFE | 5 | 0.972 |
| Forward selection | 5 | 0.978 |
| Backward elimination | 5 | 0.972 |
| Lasso (L1) | 10 | 0.983 |
| Random forest | 5 | 0.961 |

**Take-away:** 5 of 13 features keep 96-98 % accuracy (vs 98.9 %), and different methods agree that
`proline`, `flavanoids`, `alcohol`, `OD280`, `color_intensity`/`hue` matter most. Wrappers cost more but gave slightly higher accuracy.

## Choosing a method
Many features / quick first pass -> **filter**; small-medium data, best accuracy -> **wrapper**;
already using a regularised/tree model -> **embedded**. Always select inside cross-validation to avoid leakage.
