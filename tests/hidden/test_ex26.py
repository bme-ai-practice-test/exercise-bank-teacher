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

from sklearn.model_selection import TimeSeriesSplit

def test_train_always_precedes_test():
    m = load_solution()
    folds = m.ts_folds(100)
    assert len(folds) == 4
    for tr, te in folds:
        assert tr.max() < te.min() and tr[0] == 0

def test_matches_reference_exactly():
    m = load_solution()
    expected = list(TimeSeriesSplit(n_splits=4).split(np.zeros(100)))
    for (tr_e, te_e), (tr_g, te_g) in zip(expected, m.ts_folds(100)):
        np.testing.assert_array_equal(tr_g, tr_e)
        np.testing.assert_array_equal(te_g, te_e)
