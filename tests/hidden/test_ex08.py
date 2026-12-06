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

from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_candidate_count():
    m = load_solution()
    X, y = bc()
    r = m.random_search(X, y)
    assert r["n_candidates"] == 20

def test_best_score_matches_reference():
    m = load_solution()
    X, y = bc()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    dist = {"logisticregression__C": loguniform(1e-3, 1e2)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    ref = RandomizedSearchCV(pipe, dist, n_iter=20, cv=cv, scoring="accuracy", random_state=0).fit(X, y)
    assert abs(m.random_search(X, y)["best_score"] - ref.best_score_) < 1e-9
