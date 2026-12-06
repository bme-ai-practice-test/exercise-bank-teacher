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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def test_matches_reference_nested_cv():
    m = load_solution()
    X, y = bc()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    inner = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10]}, cv=StratifiedKFold(3, shuffle=True, random_state=1))
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    expected = cross_val_score(inner, X, y, cv=outer).mean()
    got = m.nested_cv_score(X, y)
    assert isinstance(got, float) and abs(got - expected) < 1e-9
