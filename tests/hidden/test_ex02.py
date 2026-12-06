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

from sklearn.preprocessing import OneHotEncoder

def test_shapes_and_unseen_category():
    m = load_solution()
    Xtr = np.array([["a"], ["b"], ["a"]], dtype=object)
    Xte = np.array([["b"], ["c"]], dtype=object)
    A, B = m.encode_categories(Xtr, Xte)
    assert A.shape == (3, 2) and B.shape == (2, 2)
    assert B[1].sum() == 0

def test_matches_reference():
    m = load_solution()
    Xtr = np.array([["x"], ["y"], ["z"], ["x"]], dtype=object)
    Xte = np.array([["z"], ["w"], ["y"]], dtype=object)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xtr)
    A, B = m.encode_categories(Xtr, Xte)
    np.testing.assert_array_equal(np.asarray(A), enc.transform(Xtr))
    np.testing.assert_array_equal(np.asarray(B), enc.transform(Xte))
