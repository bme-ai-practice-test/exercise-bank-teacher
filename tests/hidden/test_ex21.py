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

from sklearn.base import TransformerMixin, clone

def test_is_transformer_and_clone_keeps_params():
    m = load_solution()
    t = m.ClipOutliers(lower=0.05, upper=0.95)
    assert isinstance(t, TransformerMixin)
    assert t.get_params() == {"lower": 0.05, "upper": 0.95}
    assert clone(t).get_params() == {"lower": 0.05, "upper": 0.95}

def test_clips_to_training_quantiles_only():
    m = load_solution()
    Xtr = np.random.default_rng(0).normal(size=(500, 2))
    lo = np.quantile(Xtr, 0.05, axis=0)
    hi = np.quantile(Xtr, 0.95, axis=0)
    out = np.asarray(m.ClipOutliers(0.05, 0.95).fit(Xtr).transform(np.array([[100.0, -100.0], [0.0, 0.0]])))
    np.testing.assert_allclose(out[0], [hi[0], lo[1]])
    np.testing.assert_allclose(out[1], [0.0, 0.0])

def test_matches_reference_values():
    m = load_solution()
    X = np.random.default_rng(1).standard_t(df=2, size=(300, 3))
    t = m.ClipOutliers().fit(X)
    lo, hi = np.quantile(X, 0.01, axis=0), np.quantile(X, 0.99, axis=0)
    np.testing.assert_allclose(np.asarray(t.lo_), lo)
    np.testing.assert_allclose(np.asarray(t.hi_), hi)
    np.testing.assert_allclose(np.asarray(t.transform(X)), np.clip(X, lo, hi))
