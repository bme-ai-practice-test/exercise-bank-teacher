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

import pandas as pd
from sklearn.compose import ColumnTransformer

def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)

def test_structure():
    m = load_solution()
    p = m.make_preprocessor(["x"], ["c"])
    assert isinstance(p, ColumnTransformer)
    assert [n for n, _, _ in p.transformers] == ["num", "cat"]

def test_width_and_unseen_category():
    m = load_solution()
    tr = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": ["a", "b", "a", "c"]})
    te = pd.DataFrame({"x": [2.5], "c": ["zzz"]})
    p = m.make_preprocessor(["x"], ["c"]).fit(tr)
    assert _dense(p.transform(tr)).shape == (4, 4)
    out = _dense(p.transform(te))
    assert out.shape == (1, 4) and out[0, 1:].sum() == 0

def test_matches_reference():
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    m = load_solution()
    tr = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": ["a", "b", "a", "c"]})
    ref = ColumnTransformer([("num", StandardScaler(), ["x"]),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["c"])],
                            sparse_threshold=0).fit_transform(tr)
    got = _dense(m.make_preprocessor(["x"], ["c"]).fit_transform(tr))
    np.testing.assert_allclose(got, ref)
