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

from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_finds_the_driving_feature():
    m = load_solution()
    X = np.random.default_rng(0).normal(size=(300, 6))
    y = (X[:, 3] > 0).astype(int)
    r = m.most_important_feature(X, y)
    assert isinstance(r, int) and r == 3

def test_matches_reference_on_real_data():
    m = load_solution()
    X, y = bc()
    n = int(0.7 * len(y))
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[:n], y[:n])
    r = permutation_importance(pipe, X[n:], y[n:], n_repeats=10, random_state=0, scoring="accuracy")
    assert m.most_important_feature(X, y) == int(np.argmax(r.importances_mean))
