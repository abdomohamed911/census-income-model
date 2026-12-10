import numpy as np

from src.data import load_dataset, split_xy
from src.pipeline import build_preprocessor


def test_preprocessor_produces_a_clean_dense_matrix():
    train, _ = load_dataset()
    features, target = split_xy(train.iloc[:2000])
    matrix = np.asarray(build_preprocessor().fit_transform(features, target))
    assert matrix.shape[0] == 2000
    assert matrix.shape[1] > 40
    assert not np.isnan(matrix).any()
