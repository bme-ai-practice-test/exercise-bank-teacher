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

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def test_matches_sklearn_on_random_data():
    m = load_solution()
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    p = y + rng.normal(scale=0.5, size=200)
    mae, rmse, r2 = m.regression_metrics(y, p)
    assert np.isclose(mae, mean_absolute_error(y, p))
    assert np.isclose(rmse, np.sqrt(mean_squared_error(y, p)))
    assert np.isclose(r2, r2_score(y, p))

def test_constant_target_gives_zero_r2():
    m = load_solution()
    assert m.regression_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])[2] == 0.0

def test_perfect_prediction():
    m = load_solution()
    assert m.regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 0.0, 1.0)

def test_no_sklearn_import():
    assert not re.search(r"^\s*(from|import)\s+sklearn", solution_text(), re.M)
