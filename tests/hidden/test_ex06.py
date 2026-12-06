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

from sklearn.pipeline import Pipeline

def test_steps_and_order():
    m = load_solution()
    p = m.make_poly_pipeline(2)
    assert isinstance(p, Pipeline)
    assert list(p.named_steps) == ["poly", "scaler", "clf"]

def test_feature_counts_without_bias():
    m = load_solution()
    X = np.random.default_rng(0).normal(size=(50, 3))
    y = (X[:, 0] > 0).astype(int)
    assert m.make_poly_pipeline(2).fit(X, y).named_steps["poly"].n_output_features_ == 9
    assert m.make_poly_pipeline(3).fit(X, y).named_steps["poly"].n_output_features_ == 19

def test_predictions_match_reference():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    m = load_solution()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    ref = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)), ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=5000))]).fit(X, y)
    np.testing.assert_array_equal(m.make_poly_pipeline(2).fit(X, y).predict(X), ref.predict(X))
