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
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def _split():
    X, y = bc()
    rng = np.random.default_rng(0)
    neg = np.where(y == 0)[0]
    pos = rng.permutation(np.where(y == 1)[0])[:40]
    idx = rng.permutation(np.concatenate([neg, pos]))
    X, y = X[idx], y[idx]
    n = int(0.7 * len(y))
    return X[:n], y[:n], X[n:], y[n:]

def test_matches_reference_both_settings():
    m = load_solution()
    Xtr, ytr, Xte, yte = _split()
    for w in (False, True):
        cw = "balanced" if w else None
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight=cw))
        exp = recall_score(yte, pipe.fit(Xtr, ytr).predict(Xte), pos_label=1, zero_division=0)
        got = m.fit_predict_recall(Xtr, ytr, Xte, yte, w)
        assert isinstance(got, float) and abs(got - exp) < 1e-9

def test_no_sklearn_metrics_import():
    assert not re.search(r"sklearn\.metrics|from sklearn import .*\bmetrics\b", solution_text())
