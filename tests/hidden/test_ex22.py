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
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_keys_and_values_match_reference():
    m = load_solution()
    X, y = bc()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    r = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "roc_auc"])
    got = m.cv_multi_metrics(X, y)
    assert set(got) == {"accuracy", "roc_auc"}
    assert abs(got["accuracy"] - r["test_accuracy"].mean()) < 1e-9
    assert abs(got["roc_auc"] - r["test_roc_auc"].mean()) < 1e-9
