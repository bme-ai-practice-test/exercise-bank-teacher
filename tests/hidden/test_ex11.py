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
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_returns_candidate_value():
    m = load_solution()
    X, y = bc()
    c = m.best_C(X, y)
    assert isinstance(c, float)
    assert any(np.isclose(c, v) for v in np.logspace(-3, 2, 6))

def test_matches_reference_choice():
    m = load_solution()
    X, y = bc()
    grid = np.logspace(-3, 2, 6)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    _, test = validation_curve(pipe, X, y, param_name="logisticregression__C", param_range=grid,
                               cv=cv, scoring="accuracy")
    assert np.isclose(m.best_C(X, y), grid[np.argmax(test.mean(axis=1))])
