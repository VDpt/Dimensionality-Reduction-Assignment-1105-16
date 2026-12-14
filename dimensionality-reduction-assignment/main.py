"""Run the whole assignment: feature selection demo, six extraction demos, comparison.

    python main.py            # everything
    python main.py --quick    # skip the slower comparison
"""
import sys
import warnings

warnings.filterwarnings("ignore")

from dimred import compare
from dimred.feature_extraction import pca, lda, tsne, umap_reduction, autoencoder, ica
from dimred.feature_selection import demo as selection_demo


def main():
    print("#### PART 3: FEATURE SELECTION ####")
    selection_demo.main()
    print("\n#### PART 4: FEATURE EXTRACTION ####")
    for mod in (pca, lda, tsne, umap_reduction, autoencoder, ica):
        mod.main()
    if "--quick" not in sys.argv:
        print("\n#### COMPARISON ####")
        compare.main()


if __name__ == "__main__":
    main()
