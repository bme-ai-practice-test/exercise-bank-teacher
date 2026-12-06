import importlib.util
import os

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def load_solution():
    spec = importlib.util.spec_from_file_location("solution", os.environ["SOLUTION_PATH"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_matches_sklearn_on_random_labels():
    m = load_solution()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        yt = rng.integers(0, 2, 200)
        yp = rng.integers(0, 2, 200)
        p, r, f = m.precision_recall_f1(yt, yp)
        ep, er, ef, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
        assert np.isclose(p, ep) and np.isclose(r, er) and np.isclose(f, ef), seed


def test_no_predicted_positives():
    m = load_solution()
    assert m.precision_recall_f1([1, 0, 1], [0, 0, 0]) == (0.0, 0.0, 0.0)


def test_no_actual_positives():
    m = load_solution()
    p, r, f = m.precision_recall_f1([0, 0, 0], [1, 0, 1])
    assert (p, r, f) == (0.0, 0.0, 0.0)


def test_perfect_prediction():
    m = load_solution()
    assert m.precision_recall_f1([1, 0, 1, 1], [1, 0, 1, 1]) == (1.0, 1.0, 1.0)
