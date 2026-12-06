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

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def test_structure_and_grid_membership():
    m = load_solution()
    X, y = bc()
    r = m.tune_svc(X, y)
    assert set(r) == {"best_params", "best_score"}
    assert set(r["best_params"]) == {"C", "gamma"}
    assert r["best_params"]["C"] in [0.1, 1, 10]
    assert r["best_params"]["gamma"] in ["scale", 0.01, 0.1]

def test_best_score_matches_reference():
    m = load_solution()
    X, y = bc()
    pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC())])
    grid = {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    ref = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy").fit(X, y)
    assert abs(m.tune_svc(X, y)["best_score"] - ref.best_score_) < 1e-9
