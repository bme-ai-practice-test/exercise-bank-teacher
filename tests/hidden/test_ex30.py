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

from sklearn.model_selection import GroupKFold

def _groups():
    return np.random.default_rng(0).integers(0, 40, size=300)

def test_no_group_crosses_train_and_test():
    m = load_solution()
    g = _groups()
    folds = m.group_folds(g)
    assert len(folds) == 4
    for tr, te in folds:
        assert set(g[tr]).isdisjoint(set(g[te]))

def test_matches_reference_exactly():
    m = load_solution()
    g = _groups()
    expected = list(GroupKFold(n_splits=4).split(np.zeros(len(g)), groups=g))
    for (tr_e, te_e), (tr_g, te_g) in zip(expected, m.group_folds(g)):
        np.testing.assert_array_equal(np.sort(tr_g), np.sort(tr_e))
        np.testing.assert_array_equal(np.sort(te_g), np.sort(te_e))
