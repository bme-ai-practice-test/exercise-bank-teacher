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

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def test_steps_and_order():
    m = load_solution()
    p = m.build_pipeline()
    assert isinstance(p, Pipeline)
    assert list(p.named_steps) == ["impute", "scale", "clf"]

def test_predictions_match_reference_with_nan():
    m = load_solution()
    X, y = bc()
    rng = np.random.default_rng(3)
    Xm = X.copy()
    Xm[rng.random(Xm.shape) < 0.1] = np.nan
    Xtr, ytr, Xte = Xm[:400], y[:400], Xm[400:]
    ref = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=5000))]).fit(Xtr, ytr).predict(Xte)
    got = np.asarray(m.fit_and_predict(Xtr, ytr, Xte))
    assert got.shape == ref.shape
    np.testing.assert_array_equal(got, ref)
