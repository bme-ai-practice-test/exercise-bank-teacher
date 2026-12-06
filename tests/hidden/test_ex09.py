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

from sklearn.model_selection import StratifiedKFold

def test_partition_and_reference():
    m = load_solution()
    y = (np.random.default_rng(0).random(500) < 0.1).astype(int)
    folds = m.make_folds(y)
    assert len(folds) == 4
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(500))
    expected = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(np.zeros(500), y))
    for (tr_e, te_e), (tr_g, te_g) in zip(expected, folds):
        np.testing.assert_array_equal(np.sort(tr_g), np.sort(tr_e))
        np.testing.assert_array_equal(np.sort(te_g), np.sort(te_e))
