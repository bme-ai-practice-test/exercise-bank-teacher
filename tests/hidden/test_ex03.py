import importlib.util
import os

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_solution():
    spec = importlib.util.spec_from_file_location("solution", os.environ["SOLUTION_PATH"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data():
    d = load_breast_cancer()
    return d.data.astype(float), d.target


def test_make_model_is_pipeline_with_named_steps():
    m = load_solution()
    p = m.make_model()
    assert isinstance(p, Pipeline)
    assert list(p.named_steps) == ["scaler", "clf"]


def test_scaler_is_fitted_on_training_data_only():
    m = load_solution()
    X, y = _data()
    p = m.make_model().fit(X[:400], y[:400])
    np.testing.assert_allclose(p.named_steps["scaler"].mean_, X[:400].mean(axis=0))


def test_evaluate_cv_matches_reference():
    m = load_solution()
    X, y = _data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    ref = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    expected = cross_val_score(ref, X, y, cv=cv).mean()
    got = m.evaluate_cv(X, y)
    assert isinstance(got, float)
    assert abs(got - expected) < 1e-9
