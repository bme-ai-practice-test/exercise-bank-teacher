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

from sklearn.metrics import brier_score_loss

def test_brier_matches_sklearn():
    m = load_solution()
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    assert np.isclose(m.brier_score(y, p), brier_score_loss(y, p))

def test_brier_perfect_and_worst():
    m = load_solution()
    assert np.isclose(m.brier_score([0, 1], [0.0, 1.0]), 0.0)
    assert np.isclose(m.brier_score([0, 1], [1.0, 0.0]), 1.0)

def test_ece_known_example():
    m = load_solution()
    assert np.isclose(m.expected_calibration_error([1, 1, 0, 0], [0.9, 0.9, 0.1, 0.1], n_bins=5), 0.1)

def test_ece_perfect_and_probability_one():
    m = load_solution()
    assert np.isclose(m.expected_calibration_error([0, 1], [0.0, 1.0], n_bins=5), 0.0)
    assert np.isclose(m.expected_calibration_error([1, 1], [1.0, 1.0], n_bins=5), 0.0)
