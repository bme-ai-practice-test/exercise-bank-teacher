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

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_matches_reference():
    m = load_solution()
    X, y = bc()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    sizes, _, test = learning_curve(pipe, X, y, train_sizes=[0.2, 0.5, 1.0], cv=cv, scoring="accuracy")
    got = m.learning_curve_summary(X, y)
    assert set(got) == {"train_sizes", "test_mean"}
    assert [int(s) for s in got["train_sizes"]] == [int(s) for s in sizes]
    assert all(isinstance(s, int) for s in got["train_sizes"])
    np.testing.assert_allclose(got["test_mean"], test.mean(axis=1))
