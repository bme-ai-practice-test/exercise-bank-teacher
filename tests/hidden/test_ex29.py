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

def _reference(values, n_boot=1000, seed=0):
    v = np.asarray(values, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

def test_matches_reference_exactly():
    m = load_solution()
    vals = np.random.default_rng(3).normal(0.8, 0.05, size=30)
    lo, hi = m.bootstrap_ci(vals)
    elo, ehi = _reference(vals)
    assert np.isclose(lo, elo) and np.isclose(hi, ehi)

def test_interval_contains_mean_and_shrinks_with_more_data():
    m = load_solution()
    rng = np.random.default_rng(4)
    small = rng.normal(0.8, 0.05, size=10)
    large = rng.normal(0.8, 0.05, size=400)
    lo_s, hi_s = m.bootstrap_ci(small)
    lo_l, hi_l = m.bootstrap_ci(large)
    assert lo_s <= small.mean() <= hi_s
    assert (hi_l - lo_l) < (hi_s - lo_s)

def test_floats_and_reproducible():
    m = load_solution()
    vals = [0.7, 0.8, 0.9, 0.85]
    a = m.bootstrap_ci(vals)
    assert all(isinstance(x, float) for x in a)
    assert a == m.bootstrap_ci(vals)
