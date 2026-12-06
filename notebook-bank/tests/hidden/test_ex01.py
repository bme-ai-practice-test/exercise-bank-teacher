import importlib.util
import os

import numpy as np
from sklearn.impute import SimpleImputer


def load_solution():
    spec = importlib.util.spec_from_file_location("solution", os.environ["SOLUTION_PATH"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_nans_left():
    m = load_solution()
    Xtr = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]])
    Xte = np.array([[np.nan, np.nan], [2.0, 8.0]])
    a, b = m.impute_median(Xtr, Xte)
    assert not np.isnan(a).any() and not np.isnan(b).any()


def test_uses_train_median_only():
    m = load_solution()
    Xtr = np.array([[1.0], [2.0], [3.0]])
    Xte = np.array([[np.nan], [100.0]])
    _, b = m.impute_median(Xtr, Xte)
    assert b[0, 0] == 2.0


def test_inputs_not_modified():
    m = load_solution()
    Xtr = np.array([[1.0, np.nan], [3.0, 4.0]])
    Xte = np.array([[np.nan, 1.0]])
    before = (Xtr.copy(), Xte.copy())
    m.impute_median(Xtr, Xte)
    np.testing.assert_array_equal(np.isnan(Xtr), np.isnan(before[0]))
    np.testing.assert_array_equal(np.isnan(Xte), np.isnan(before[1]))


def test_matches_reference_on_real_data():
    from sklearn.datasets import load_breast_cancer
    m = load_solution()
    X = load_breast_cancer().data.astype(float)
    rng = np.random.default_rng(0)
    X[rng.random(X.shape) < 0.15] = np.nan
    Xtr, Xte = X[:400], X[400:]
    a, b = m.impute_median(Xtr, Xte)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    np.testing.assert_allclose(a, imp.transform(Xtr))
    np.testing.assert_allclose(b, imp.transform(Xte))
