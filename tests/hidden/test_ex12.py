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

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def test_returns_odd_int_in_range():
    m = load_solution()
    X, y = bc()
    k = m.choose_k(X, y)
    assert isinstance(k, int) and k in range(1, 22, 2)

def test_matches_reference_choice():
    m = load_solution()
    X, y = bc()
    ks = list(range(1, 22, 2))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
                              X, y, cv=cv).mean() for k in ks]
    assert m.choose_k(X, y) == ks[int(np.argmax(scores))]
