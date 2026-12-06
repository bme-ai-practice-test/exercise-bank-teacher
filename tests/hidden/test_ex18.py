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

from sklearn.metrics import f1_score

def _data(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.3 * y + 0.7 * rng.random(300), 0, 1)
    return y, p

def test_result_is_on_grid_and_maximises_f1():
    m = load_solution()
    y, p = _data(0)
    grid = np.linspace(0.05, 0.95, 19)
    t = m.best_threshold(y, p)
    assert isinstance(t, float) and any(np.isclose(t, g) for g in grid)
    f_best = f1_score(y, (p >= t).astype(int), zero_division=0)
    for g in grid:
        assert f_best >= f1_score(y, (p >= g).astype(int), zero_division=0) - 1e-12

def test_matches_reference_choice():
    m = load_solution()
    y, p = _data(1)
    grid = np.linspace(0.05, 0.95, 19)
    scores = [f1_score(y, (p >= g).astype(int), zero_division=0) for g in grid]
    assert np.isclose(m.best_threshold(y, p), grid[int(np.argmax(scores))])
