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

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

def test_pure_noise_is_not_inflated():
    m = load_solution()
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 500)), rng.integers(0, 2, 100)
    score = m.honest_cv_score(X, y)
    assert isinstance(score, float)
    assert score < 0.62, f"score {score:.3f} suggests selection leakage"

def test_matches_reference_on_structured_data():
    m = load_solution()
    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 30))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    pipe = make_pipeline(SelectKBest(f_classif, k=5), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    assert abs(m.honest_cv_score(X, y) - cross_val_score(pipe, X, y, cv=cv).mean()) < 1e-9
