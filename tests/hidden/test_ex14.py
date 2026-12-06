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

import pytest
from sklearn.metrics import roc_auc_score

def test_matches_sklearn_with_ties():
    m = load_solution()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, 100)
        s = rng.integers(0, 5, 100).astype(float)
        if y.min() == y.max():
            continue
        assert np.isclose(m.roc_auc(y, s), roc_auc_score(y, s)), seed

def test_perfect_and_reversed():
    m = load_solution()
    assert np.isclose(m.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
    assert np.isclose(m.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

def test_all_tied_gives_half():
    m = load_solution()
    assert np.isclose(m.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

def test_single_class_raises():
    m = load_solution()
    with pytest.raises(ValueError):
        m.roc_auc([1, 1, 1], [0.1, 0.2, 0.3])

def test_no_sklearn_metrics_import():
    assert not re.search(r"sklearn\.metrics|from sklearn import .*\bmetrics\b", solution_text())
