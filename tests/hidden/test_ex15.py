import importlib.util
import os
import re
import sys

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine

def load_solution():
    spec = importlib.util.spec_from_file_location("solution", os.environ["SOLUTION_PATH"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def solution_text():
    return open(os.environ["SOLUTION_PATH"], encoding="utf-8").read()

def bc():
    d = load_breast_cancer()
    return d.data.astype(float), d.target

from sklearn.metrics import confusion_matrix as sk_cm

def test_matches_sklearn_multiclass():
    m = load_solution()
    for seed in range(10):
        rng = np.random.default_rng(seed)
        yt = rng.integers(0, 4, 150)
        yp = rng.integers(0, 4, 150)
        np.testing.assert_array_equal(m.confusion_matrix(yt, yp, [0, 1, 2, 3]), sk_cm(yt, yp, labels=[0, 1, 2, 3]))

def test_label_order_and_missing_predictions():
    m = load_solution()
    yt, yp, labels = [2, 2, 0], [2, 0, 0], [2, 0, 1]
    np.testing.assert_array_equal(m.confusion_matrix(yt, yp, labels), sk_cm(yt, yp, labels=labels))

def test_rows_are_true_labels_and_unknown_ignored():
    m = load_solution()
    assert m.confusion_matrix([0, 0], [1, 1], [0, 1]).tolist() == [[0, 2], [0, 0]]
    assert m.confusion_matrix([0, 9], [0, 0], [0, 1]).tolist() == [[1, 0], [0, 0]]

def test_no_sklearn_metrics_import():
    assert not re.search(r"sklearn\.metrics|from sklearn import .*\bmetrics\b", solution_text())
