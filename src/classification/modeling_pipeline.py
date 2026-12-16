"""Build the complete booking-to-prediction pipeline."""

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing.pipelines import make_classification_preprocessor

PCA_COMPONENTS = 30


def make_dense_float32(values):
    """Keep the LDA conversion inside the fitted pipeline and limit its memory."""
    values = values.astype(np.float32, copy=False)
    return values.toarray() if sparse.issparse(values) else values


def make_pipeline(classifier, representation="original"):
    steps = [("preprocessor", make_classification_preprocessor())]
    if representation == "pca":
        steps.append(("pca", PCA(n_components=PCA_COMPONENTS, svd_solver="arpack",
                                 random_state=42)))
    elif representation == "lda":
        steps.append(("dense", FunctionTransformer(make_dense_float32)))
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1, solver="svd")))
    elif representation != "original":
        raise ValueError(f"Unknown representation: {representation}")

    steps.append(("classifier", classifier))
    return Pipeline(steps)
