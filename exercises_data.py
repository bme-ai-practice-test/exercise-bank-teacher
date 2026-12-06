"""All exercises. Each entry: id, title, task (markdown), stub (student), reference (teacher only)."""

EXERCISES = [
{"id": "ex01", "title": "Exercise 01: Median imputation without leakage",
 "task": """Implement `impute_median(X_train, X_test)`.

- Learn the per-column medians **only from `X_train`**.
- Fill the NaNs in both arrays with those medians.
- Return `(X_train_imputed, X_test_imputed)`. Do not modify the inputs.""",
 "stub": """import numpy as np

def impute_median(X_train, X_test):
    # Your code here. Learn medians from X_train only.
    pass
""",
 "reference": """import numpy as np
from sklearn.impute import SimpleImputer

def impute_median(X_train, X_test):
    imp = SimpleImputer(strategy="median").fit(X_train)
    return imp.transform(X_train), imp.transform(X_test)
"""},

{"id": "ex02", "title": "Exercise 02: One-hot encoding with unseen categories",
 "task": """Implement `encode_categories(X_train, X_test)`.

- Fit the encoder on `X_train` only.
- Return dense one-hot arrays `(A, B)`.
- A category that appears only in `X_test` must not create a column; its row is all zeros.""",
 "stub": """from sklearn.preprocessing import OneHotEncoder

def encode_categories(X_train, X_test):
    # Your code here. Fit on X_train only. Return dense arrays.
    pass
""",
 "reference": """from sklearn.preprocessing import OneHotEncoder

def encode_categories(X_train, X_test):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_train)
    return enc.transform(X_train), enc.transform(X_test)
"""},

{"id": "ex03", "title": "Exercise 03: Scaling without leakage",
 "task": """Implement two functions.

1. `make_model()` returns a `Pipeline` with exactly two steps: `"scaler"` (`StandardScaler`) and `"clf"` (`LogisticRegression(max_iter=1000)`).
2. `evaluate_cv(X, y)` returns the mean accuracy of `make_model()` under `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)` with `cross_val_score`, as a Python float.

The scaler must be inside the pipeline.""",
 "stub": """from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

def make_model():
    # Your code here.
    pass

def evaluate_cv(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

def make_model():
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])

def evaluate_cv(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return float(cross_val_score(make_model(), X, y, cv=cv).mean())
"""},

{"id": "ex04", "title": "Exercise 04: A ColumnTransformer preprocessor",
 "task": """Implement `make_preprocessor(num_cols, cat_cols)`. Return a `ColumnTransformer` with two transformers:

- `"num"`: `StandardScaler()` on `num_cols`
- `"cat"`: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `cat_cols`

The output must be dense.""",
 "stub": """from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_preprocessor(num_cols, cat_cols):
    # Your code here.
    pass
""",
 "reference": """from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def make_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        [("num", StandardScaler(), num_cols),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        sparse_threshold=0)
"""},

{"id": "ex05", "title": "Exercise 05: Log-transforming features inside a pipeline",
 "task": """Implement two functions.

1. `make_log_transformer()` returns a `FunctionTransformer` that applies `np.log1p`.
2. `evaluate_log(X, y)` returns the mean 5-fold accuracy (`StratifiedKFold(5, shuffle=True, random_state=0)`) of a `Pipeline` with steps `"log"` (the transformer) and `"clf"` (`LogisticRegression(max_iter=5000)`), as a Python float.""",
 "stub": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def make_log_transformer():
    # Your code here.
    pass

def evaluate_log(X, y):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def make_log_transformer():
    return FunctionTransformer(np.log1p)

def evaluate_log(X, y):
    pipe = Pipeline([("log", make_log_transformer()), ("clf", LogisticRegression(max_iter=5000))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return float(cross_val_score(pipe, X, y, cv=cv).mean())
"""},

{"id": "ex06", "title": "Exercise 06: Polynomial features in a pipeline",
 "task": """Implement `make_poly_pipeline(degree)`. Return a `Pipeline` with steps, in order:

1. `"poly"`: `PolynomialFeatures(degree=degree, include_bias=False)`
2. `"scaler"`: `StandardScaler()`
3. `"clf"`: `LogisticRegression(max_iter=5000)`""",
 "stub": """from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression

def make_poly_pipeline(degree):
    # Your code here.
    pass
""",
 "reference": """from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

def make_poly_pipeline(degree):
    return Pipeline([("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                     ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000))])
"""},

{"id": "ex07", "title": "Exercise 07: Hyperparameter search with GridSearchCV",
 "task": """Implement `tune_svc(X, y)`.

- Pipeline: `StandardScaler` (step `"scaler"`), then `SVC()` (step `"svc"`).
- Grid: `svc__C` in `[0.1, 1, 10]`, `svc__gamma` in `["scale", 0.01, 0.1]`.
- `GridSearchCV` with `StratifiedKFold(5, shuffle=True, random_state=0)` and `scoring="accuracy"`.
- Return `{"best_params": {"C": ..., "gamma": ...}, "best_score": float}`.""",
 "stub": """from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def tune_svc(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def tune_svc(X, y):
    pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC())])
    grid = {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy").fit(X, y)
    return {"best_params": {"C": gs.best_params_["svc__C"], "gamma": gs.best_params_["svc__gamma"]},
            "best_score": float(gs.best_score_)}
"""},

{"id": "ex08", "title": "Exercise 08: Randomized hyperparameter search",
 "task": """Implement `random_search(X, y)`.

- Pipeline: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))`. The classifier step is named `logisticregression`.
- Distribution: `{"logisticregression__C": loguniform(1e-3, 1e2)}` from `scipy.stats`.
- `RandomizedSearchCV(n_iter=20, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="accuracy", random_state=0)`.
- Return `{"best_score": float, "n_candidates": int}`.""",
 "stub": """from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def random_search(X, y):
    # Your code here.
    pass
""",
 "reference": """from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def random_search(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    dist = {"logisticregression__C": loguniform(1e-3, 1e2)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rs = RandomizedSearchCV(pipe, dist, n_iter=20, cv=cv, scoring="accuracy", random_state=0).fit(X, y)
    return {"best_score": float(rs.best_score_), "n_candidates": len(rs.cv_results_["params"])}
"""},

{"id": "ex09", "title": "Exercise 09: Stratified folds for an imbalanced target",
 "task": """Implement `make_folds(y)`. Return a list of `(train_idx, test_idx)` from `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)`.

Use the stratified splitter, not plain `KFold`.""",
 "stub": """import numpy as np
from sklearn.model_selection import StratifiedKFold

def make_folds(y):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.model_selection import StratifiedKFold

def make_folds(y):
    return list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
"""},

{"id": "ex10", "title": "Exercise 10: Nested cross-validation",
 "task": """Implement `nested_cv_score(X, y)`.

- Inner: `GridSearchCV` over `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])`, grid `clf__C` in `[0.1, 1, 10]`, with `StratifiedKFold(3, shuffle=True, random_state=1)`.
- Outer: `cross_val_score` with `StratifiedKFold(5, shuffle=True, random_state=0)`.
- Return the mean outer score as a float.""",
 "stub": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def nested_cv_score(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def nested_cv_score(X, y):
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))])
    inner = GridSearchCV(pipe, {"clf__C": [0.1, 1, 10]}, cv=StratifiedKFold(3, shuffle=True, random_state=1))
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(inner, X, y, cv=outer).mean())
"""},

{"id": "ex11", "title": "Exercise 11: Choosing C with a validation curve",
 "task": """Implement `best_C(X, y)`. Return the value of `C` that maximises the mean 5-fold accuracy of `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))`.

- Candidates: `np.logspace(-3, 2, 6)`.
- Use `validation_curve` with `param_name="logisticregression__C"`, `scoring="accuracy"`, `StratifiedKFold(5, shuffle=True, random_state=0)`.
- Return a Python float.""",
 "stub": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def best_C(X, y):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def best_C(X, y):
    grid = np.logspace(-3, 2, 6)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    _, test = validation_curve(pipe, X, y, param_name="logisticregression__C",
                               param_range=grid, cv=cv, scoring="accuracy")
    return float(grid[np.argmax(test.mean(axis=1))])
"""},

{"id": "ex12", "title": "Exercise 12: Choosing k for k-nearest neighbours",
 "task": """Implement `choose_k(X, y)`.

- Pipeline: `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))`.
- Candidates: `k` in `range(1, 22, 2)`.
- Mean accuracy with `StratifiedKFold(5, shuffle=True, random_state=0)`.
- Return the best `k` as an `int`. On ties, return the smallest.""",
 "stub": """import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def choose_k(X, y):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def choose_k(X, y):
    ks = list(range(1, 22, 2))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
                              X, y, cv=cv).mean() for k in ks]
    return int(ks[int(np.argmax(scores))])
"""},

{"id": "ex13", "title": "Exercise 13: Precision, recall and F1 from scratch",
 "task": """Implement `precision_recall_f1(y_true, y_pred)`. Labels are 0/1, the positive class is 1. Return `(precision, recall, f1)` as Python floats.

- No predicted positives: precision is `0.0`.
- No actual positives: recall is `0.0`.
- precision + recall = 0: F1 is `0.0`.

Do not import from scikit-learn. Count TP, FP and FN yourself.""",
 "stub": """import numpy as np

def precision_recall_f1(y_true, y_pred):
    # Your code here.
    pass
""",
 "reference": """import numpy as np

def precision_recall_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f1)
"""},

{"id": "ex14", "title": "Exercise 14: ROC-AUC from scratch",
 "task": """Implement `roc_auc(y_true, y_score)`. Labels are 0/1.

Use the rank formulation: the probability that a random positive scores higher than a random negative, with ties counted as half. Use average ranks for ties (for example `scipy.stats.rankdata`).

- Raise `ValueError` if only one class is present.
- Do not import `sklearn.metrics`.""",
 "stub": """import numpy as np

def roc_auc(y_true, y_score):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from scipy.stats import rankdata

def roc_auc(y_true, y_score):
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both classes must be present")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
"""},

{"id": "ex15", "title": "Exercise 15: Multi-class confusion matrix from scratch",
 "task": """Implement `confusion_matrix(y_true, y_pred, labels)`.

- Return an integer array `C` where `C[i, j]` counts samples with true label `labels[i]` and predicted label `labels[j]`.
- The order of `labels` defines the row and column order.
- Ignore samples whose true or predicted label is not in `labels`.
- Do not import `sklearn.metrics`.""",
 "stub": """import numpy as np

def confusion_matrix(y_true, y_pred, labels):
    # Your code here.
    pass
""",
 "reference": """import numpy as np

def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            C[idx[t], idx[p]] += 1
    return C
"""},

{"id": "ex16", "title": "Exercise 16: Class weights for an imbalanced problem",
 "task": """Implement `fit_predict_recall(X_train, y_train, X_test, y_test, use_weights)`.

- Model: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight=...))`. Use `"balanced"` if `use_weights` is True, otherwise `None`.
- Fit on the training data, predict on the test data.
- Return the recall of class 1 as a Python float (0.0 if there are no actual positives).
- Do not use `sklearn.metrics`. Compute TP and FN yourself.""",
 "stub": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_predict_recall(X_train, y_train, X_test, y_test, use_weights):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit_predict_recall(X_train, y_train, X_test, y_test, use_weights):
    cw = "balanced" if use_weights else None
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight=cw))
    pipe.fit(X_train, y_train)
    pred = np.asarray(pipe.predict(X_test))
    y = np.asarray(y_test)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return float(tp / (tp + fn)) if tp + fn else 0.0
"""},

{"id": "ex17", "title": "Exercise 17: Brier score and expected calibration error",
 "task": """Implement two functions, without `sklearn.metrics`.

1. `brier_score(y_true, y_prob)`: mean of `(y_prob - y_true)**2`.
2. `expected_calibration_error(y_true, y_prob, n_bins=5)`: bin index is `min(int(p * n_bins), n_bins - 1)`. For each non-empty bin, take `|mean(y) - mean(p)|` weighted by the bin's share of samples. Return the sum as a float.""",
 "stub": """import numpy as np

def brier_score(y_true, y_prob):
    # Your code here.
    pass

def expected_calibration_error(y_true, y_prob, n_bins=5):
    # Your code here.
    pass
""",
 "reference": """import numpy as np

def brier_score(y_true, y_prob):
    y = np.asarray(y_true, float)
    p = np.asarray(y_prob, float)
    return float(np.mean((p - y) ** 2))

def expected_calibration_error(y_true, y_prob, n_bins=5):
    y = np.asarray(y_true, float)
    p = np.asarray(y_prob, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
"""},

{"id": "ex18", "title": "Exercise 18: Choosing a decision threshold for F1",
 "task": """Implement `best_threshold(y_true, y_prob)`.

- Candidate thresholds: `np.linspace(0.05, 0.95, 19)`.
- Predict class 1 when `y_prob >= threshold`.
- Return the threshold with the highest F1 for class 1 (`f1_score(..., zero_division=0)`). On ties, return the smallest. Return a Python float.""",
 "stub": """import numpy as np
from sklearn.metrics import f1_score

def best_threshold(y_true, y_prob):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.metrics import f1_score

def best_threshold(y_true, y_prob):
    grid = np.linspace(0.05, 0.95, 19)
    scores = [f1_score(y_true, (np.asarray(y_prob) >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])
"""},

{"id": "ex19", "title": "Exercise 19: Pipeline basics",
 "task": """Implement two functions.

1. `build_pipeline()` returns a `Pipeline` with steps in order: `"impute"` (`SimpleImputer(strategy="median")`), `"scale"` (`StandardScaler()`), `"clf"` (`LogisticRegression(max_iter=5000)`).
2. `fit_and_predict(X_train, y_train, X_test)` fits `build_pipeline()` on the training data and returns predictions for `X_test` as a numpy array. The test data may contain NaN.""",
 "stub": """from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_pipeline():
    # Your code here.
    pass

def fit_and_predict(X_train, y_train, X_test):
    # Your code here.
    pass
""",
 "reference": """from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_pipeline():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000))])

def fit_and_predict(X_train, y_train, X_test):
    return build_pipeline().fit(X_train, y_train).predict(X_test)
"""},

{"id": "ex20", "title": "Exercise 20: Feature selection without leakage",
 "task": """Implement `honest_cv_score(X, y)`.

- Pipeline: `make_pipeline(SelectKBest(f_classif, k=5), LogisticRegression(max_iter=5000))`.
- Score with `StratifiedKFold(5, shuffle=True, random_state=0)` and `cross_val_score`.
- Return the mean as a float.

The selector must be inside the pipeline. Selecting on all data first leaks information.""",
 "stub": """from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

def honest_cv_score(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

def honest_cv_score(X, y):
    pipe = make_pipeline(SelectKBest(f_classif, k=5), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(pipe, X, y, cv=cv).mean())
"""},

{"id": "ex21", "title": "Exercise 21: A custom transformer that clips outliers",
 "task": """Implement the class `ClipOutliers`, a scikit-learn transformer.

- `__init__(self, lower=0.01, upper=0.99)`: only store the parameters unchanged, so `get_params()` and `clone` work.
- `fit(X, y=None)`: learn the `lower` and `upper` quantiles **per column from X only**, store them as `lo_` and `hi_`, return `self`.
- `transform(X)`: clip each column to `[lo_, hi_]`, return a numpy array.

Inherit from `BaseEstimator` and `TransformerMixin`.""",
 "stub": """import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class ClipOutliers(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        # Your code here.
        pass

    def transform(self, X):
        # Your code here.
        pass
""",
 "reference": """import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class ClipOutliers(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.quantile(X, self.lower, axis=0)
        self.hi_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)
"""},

{"id": "ex22", "title": "Exercise 22: Several metrics in one cross-validation run",
 "task": """Implement `cv_multi_metrics(X, y)`.

- Pipeline: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))`.
- `cross_validate` with `StratifiedKFold(5, shuffle=True, random_state=0)` and `scoring=["accuracy", "roc_auc"]`.
- Return `{"accuracy": float, "roc_auc": float}` with the mean test score of each.""",
 "stub": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def cv_multi_metrics(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def cv_multi_metrics(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    r = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "roc_auc"])
    return {"accuracy": float(r["test_accuracy"].mean()), "roc_auc": float(r["test_roc_auc"].mean())}
"""},

{"id": "ex23", "title": "Exercise 23: Learning curve summary",
 "task": """Implement `learning_curve_summary(X, y)`.

- Pipeline: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))`.
- `learning_curve` with `train_sizes=[0.2, 0.5, 1.0]`, `StratifiedKFold(5, shuffle=True, random_state=0)`, `scoring="accuracy"`.
- Return `{"train_sizes": [int, ...], "test_mean": [float, ...]}`, where `test_mean` is the mean test score across folds for each size.""",
 "stub": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def learning_curve_summary(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def learning_curve_summary(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    sizes, _, test = learning_curve(pipe, X, y, train_sizes=[0.2, 0.5, 1.0], cv=cv, scoring="accuracy")
    return {"train_sizes": [int(s) for s in sizes], "test_mean": [float(v) for v in test.mean(axis=1)]}
"""},

{"id": "ex24", "title": "Exercise 24: Which feature matters? Permutation importance",
 "task": """Implement `most_important_feature(X, y)`. Return the index (an `int`) of the most important feature.

1. Use the first 70% of rows for training and the rest for evaluation (keep the order).
2. Fit `make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))` on the training part.
3. `permutation_importance` on the evaluation part with `n_repeats=10`, `random_state=0`, `scoring="accuracy"`.
4. Return the index of the largest `importances_mean`.""",
 "stub": """import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def most_important_feature(X, y):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def most_important_feature(X, y):
    X = np.asarray(X)
    y = np.asarray(y)
    n = int(0.7 * len(y))
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[:n], y[:n])
    r = permutation_importance(pipe, X[n:], y[n:], n_repeats=10, random_state=0, scoring="accuracy")
    return int(np.argmax(r.importances_mean))
"""},

{"id": "ex25", "title": "Exercise 25: Regression metrics from scratch",
 "task": """Implement `regression_metrics(y_true, y_pred)`. Return `(mae, rmse, r2)` as Python floats.

- `mae`: mean absolute error. `rmse`: square root of the mean squared error.
- `r2 = 1 - SS_res / SS_tot`. If `SS_tot` is 0 (constant `y_true`), return `0.0`.
- Do not import scikit-learn.""",
 "stub": """import numpy as np

def regression_metrics(y_true, y_pred):
    # Your code here.
    pass
""",
 "reference": """import numpy as np

def regression_metrics(y_true, y_pred):
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    err = y - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return mae, rmse, float(r2)
"""},

{"id": "ex26", "title": "Exercise 26: Time-ordered splits",
 "task": """Implement `ts_folds(n_samples)`. Return a list of `(train_idx, test_idx)` from `TimeSeriesSplit(n_splits=4)` applied to `np.zeros(n_samples)`.

Use the time-series splitter, not shuffled folds: training data must always come before the test data.""",
 "stub": """import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def ts_folds(n_samples):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def ts_folds(n_samples):
    return list(TimeSeriesSplit(n_splits=4).split(np.zeros(n_samples)))
"""},

{"id": "ex27", "title": "Exercise 27: One-vs-rest for multi-class classification",
 "task": """Implement `ovr_accuracy(X, y)`. Return the mean 5-fold accuracy (`StratifiedKFold(5, shuffle=True, random_state=0)`, `cross_val_score`) of:

`make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=5000)))`

as a Python float. The data has three classes.""",
 "stub": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def ovr_accuracy(X, y):
    # Your code here.
    pass
""",
 "reference": """from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def ovr_accuracy(X, y):
    pipe = make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=5000)))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(pipe, X, y, cv=cv).mean())
"""},

{"id": "ex28", "title": "Exercise 28: Calibrating probabilities",
 "task": """Implement `calibrate_and_score(X_train, y_train, X_test, y_test)`. Return the Brier score of the predicted probabilities on the test set, as a float (lower is better).

- Base model: `GaussianNB()`, wrapped in `CalibratedClassifierCV(method="isotonic", cv=5)`, fitted on the training data only.
- Probability of class 1: `predict_proba(X_test)[:, 1]`.
- Score with `brier_score_loss(y_test, probabilities)`.""",
 "stub": """from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.naive_bayes import GaussianNB

def calibrate_and_score(X_train, y_train, X_test, y_test):
    # Your code here.
    pass
""",
 "reference": """from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.naive_bayes import GaussianNB

def calibrate_and_score(X_train, y_train, X_test, y_test):
    clf = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_train, y_train)
    return float(brier_score_loss(y_test, clf.predict_proba(X_test)[:, 1]))
"""},

{"id": "ex29", "title": "Exercise 29: Bootstrap confidence interval for a mean",
 "task": """Implement `bootstrap_ci(values, n_boot=1000, seed=0)`. Return the 95% percentile interval of the mean as `(low, high)` floats.

The procedure must be exactly this, so results are reproducible:

1. `rng = np.random.default_rng(seed)`
2. Repeat `n_boot` times: `idx = rng.integers(0, n, size=n)` with `n = len(values)`, and record `values[idx].mean()`.
3. Return `np.percentile(means, 2.5)` and `np.percentile(means, 97.5)`.""",
 "stub": """import numpy as np

def bootstrap_ci(values, n_boot=1000, seed=0):
    # Your code here.
    pass
""",
 "reference": """import numpy as np

def bootstrap_ci(values, n_boot=1000, seed=0):
    v = np.asarray(values, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
"""},

{"id": "ex30", "title": "Exercise 30: Group-aware splits",
 "task": """Some datasets have several rows per subject (for example repeated measurements of one patient). Rows of the same subject must never be split between training and test.

Implement `group_folds(groups)`. Return a list of `(train_idx, test_idx)` from `GroupKFold(n_splits=4)`, applied to `np.zeros(len(groups))` with `groups=groups`.""",
 "stub": """import numpy as np
from sklearn.model_selection import GroupKFold

def group_folds(groups):
    # Your code here.
    pass
""",
 "reference": """import numpy as np
from sklearn.model_selection import GroupKFold

def group_folds(groups):
    g = np.asarray(groups)
    return list(GroupKFold(n_splits=4).split(np.zeros(len(g)), groups=g))
"""},
]
