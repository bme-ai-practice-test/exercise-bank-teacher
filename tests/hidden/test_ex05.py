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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def test_transformer_is_log1p():
    m = load_solution()
    t = m.make_log_transformer()
    assert isinstance(t, FunctionTransformer)
    x = np.array([[0.0, 9.0, 99.0]])
    np.testing.assert_allclose(t.fit_transform(x), np.log1p(x))

def test_evaluate_matches_reference():
    m = load_solution()
    X, y = bc()
    pipe = Pipeline([("log", FunctionTransformer(np.log1p)), ("clf", LogisticRegression(max_iter=5000))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    expected = cross_val_score(pipe, X, y, cv=cv).mean()
    got = m.evaluate_log(X, y)
    assert isinstance(got, float) and abs(got - expected) < 1e-9
