"""Dataset access for hidden tests. Reads the OpenML snapshot from data/ (committed in the teacher repo).
If the snapshot is missing, it stops with an error, so grading never silently uses different data.
For local development before the snapshot exists, set ALLOW_BUNDLED=1 to use scikit-learn's bundled data."""
import os
from types import SimpleNamespace

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


def _load(name):
    path = os.path.join(DATA_DIR, f"{name}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return SimpleNamespace(data=z["X"].astype(float), target=z["y"])
    if os.environ.get("ALLOW_BUNDLED") == "1":
        from sklearn import datasets
        d = datasets.load_breast_cancer() if name == "breast_cancer" else datasets.load_wine()
        return SimpleNamespace(data=d.data.astype(float), target=d.target)
    raise RuntimeError(f"OpenML snapshot missing: {path}. Run tools/snapshot_openml.py and commit data/.")


def load_breast_cancer():
    return _load("breast_cancer")


def load_wine():
    return _load("wine")
