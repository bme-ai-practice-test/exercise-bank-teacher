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

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.naive_bayes import GaussianNB

def test_matches_reference_and_range():
    m = load_solution()
    X, y = bc()
    Xtr, ytr, Xte, yte = X[:400], y[:400], X[400:], y[400:]
    clf = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(Xtr, ytr)
    expected = brier_score_loss(yte, clf.predict_proba(Xte)[:, 1])
    got = m.calibrate_and_score(Xtr, ytr, Xte, yte)
    assert isinstance(got, float) and abs(got - expected) < 1e-9
    assert 0.0 <= got <= 1.0
