"""Run ONCE on your own machine (needs internet). Downloads the OpenML datasets and saves
a local snapshot to data/*.npz. Commit data/ to the TEACHER repo, so grading never depends on
OpenML being online.

Usage:  python tools/snapshot_openml.py
Datasets are looked up by OpenML NAME ("wdbc", "wine"). The script checks shapes, class counts
and target values, and prints what it found if they do not match.
"""
import os
import sys

import numpy as np
from sklearn.datasets import fetch_openml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data")

# local name: (OpenML dataset name, expected shape, expected class counts)
# Looked up by NAME (not id), so a wrong id cannot silently select a different dataset.
DATASETS = {
    "breast_cancer": ("wdbc", (569, 30), {0: 212, 1: 357}),   # WDBC; M -> 0 (malignant), B -> 1
    "wine": ("wine", (178, 13), {0: 59, 1: 71, 2: 48}),
}


def encode_target(name, y):
    values = sorted({str(v) for v in y})
    if name == "breast_cancer":
        if set(values) == {"B", "M"}:
            mapping = {"M": 0, "B": 1}
        elif len(values) == 2:
            # Numeric coding: the larger class is benign (1), the smaller is malignant (0).
            # The class-count check after this step verifies the mapping (212 malignant, 357 benign).
            counts = {v: int(np.sum(np.asarray([str(x) for x in y]) == v)) for v in values}
            benign = max(counts, key=counts.get)
            malignant = min(counts, key=counts.get)
            mapping = {malignant: 0, benign: 1}
        else:
            raise ValueError(f"target values {values}, expected 2 classes")
        return np.array([mapping[str(v)] for v in y], dtype=int)
    if len(values) != 3:
        raise ValueError(f"target values {values}, expected 3 classes")
    mapping = {v: i for i, v in enumerate(values)}
    return np.array([mapping[str(v)] for v in y], dtype=int)


def main():
    os.makedirs(OUT, exist_ok=True)
    ok = True
    for name, (openml_name, shape, counts) in DATASETS.items():
        try:
            d = fetch_openml(name=openml_name, version=1, as_frame=False, parser="auto")
            X = np.asarray(d.data, dtype=float)
            y = encode_target(name, d.target)
        except Exception as e:
            print(f"[FAIL] {name} (openml name '{openml_name}'): {type(e).__name__}: {e}")
            ok = False
            continue
        got_counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
        problems = []
        if X.shape != shape:
            problems.append(f"shape {X.shape}, expected {shape}")
        if got_counts != counts:
            problems.append(f"class counts {got_counts}, expected {counts}")
        if problems:
            print(f"[FAIL] {name} (openml name '{openml_name}'): " + "; ".join(problems))
            ok = False
            continue
        path = os.path.join(OUT, f"{name}.npz")
        np.savez_compressed(path, X=X, y=y)
        print(f"[OK]   {name} (openml name '{openml_name}') shape={X.shape} counts={got_counts} -> {path}")
    if not ok:
        print("Snapshot incomplete. Check the data_id values on openml.org before committing.")
        return 1
    print("Done. Commit the data/ folder to exercise-bank-teacher.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
