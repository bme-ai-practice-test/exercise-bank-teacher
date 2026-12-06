"""Builds two notebooks from one source of truth:
- student/hw38_exercise_bank.ipynb : stubs only (goes into the student template repo)
- teacher/solved_reference.ipynb   : reference solutions (teacher only, used to test the grader)
Solution cells are tagged 'solution-exNN'. The grader extracts only those cells."""
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

EXERCISES = [
    {
        "id": "ex01",
        "title": "Exercise 01: Median imputation without leakage",
        "task": (
            "Implement `impute_median(X_train, X_test)`.\n\n"
            "- `X_train`, `X_test`: 2D numpy arrays, missing values are `np.nan`.\n"
            "- Learn the per-column medians **only from `X_train`**.\n"
            "- Fill the NaNs in both arrays with those medians.\n"
            "- Return `(X_train_imputed, X_test_imputed)` as numpy arrays.\n"
            "- Do not modify the input arrays.\n\n"
            "*Why:* if the medians are computed on the test data too, information from the test set leaks into training."
        ),
        "stub": (
            "import numpy as np\n\n"
            "def impute_median(X_train, X_test):\n"
            "    # Your code here. Learn medians from X_train only.\n"
            "    pass\n"
        ),
        "reference": (
            "import numpy as np\n"
            "from sklearn.impute import SimpleImputer\n\n"
            "def impute_median(X_train, X_test):\n"
            "    imp = SimpleImputer(strategy=\"median\").fit(X_train)\n"
            "    return imp.transform(X_train), imp.transform(X_test)\n"
        ),
    },
    {
        "id": "ex03",
        "title": "Exercise 03: Scaling without leakage",
        "task": (
            "Implement two functions.\n\n"
            "1. `make_model()` returns a scikit-learn `Pipeline` with exactly two steps, named `\"scaler\"` "
            "(a `StandardScaler`) and `\"clf\"` (a `LogisticRegression(max_iter=1000)`).\n"
            "2. `evaluate_cv(X, y)` returns the mean accuracy of `make_model()` under "
            "`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, computed with `cross_val_score`. "
            "Return a Python float.\n\n"
            "*Why:* the scaler must be inside the pipeline so it is refitted on each training fold."
        ),
        "stub": (
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.model_selection import StratifiedKFold, cross_val_score\n\n"
            "def make_model():\n"
            "    # Your code here.\n"
            "    pass\n\n"
            "def evaluate_cv(X, y):\n"
            "    # Your code here.\n"
            "    pass\n"
        ),
        "reference": (
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.model_selection import StratifiedKFold, cross_val_score\n\n"
            "def make_model():\n"
            "    return Pipeline([(\"scaler\", StandardScaler()), (\"clf\", LogisticRegression(max_iter=1000))])\n\n"
            "def evaluate_cv(X, y):\n"
            "    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)\n"
            "    return float(cross_val_score(make_model(), X, y, cv=cv).mean())\n"
        ),
    },
    {
        "id": "ex13",
        "title": "Exercise 13: Precision, recall and F1 from scratch",
        "task": (
            "Implement `precision_recall_f1(y_true, y_pred)`. Labels are 0/1, the positive class is 1. "
            "Return `(precision, recall, f1)` as Python floats.\n\n"
            "- If there are no predicted positives, precision is `0.0`.\n"
            "- If there are no actual positives, recall is `0.0`.\n"
            "- If precision + recall is 0, F1 is `0.0`.\n\n"
            "Do not import from scikit-learn in this cell. Count TP, FP and FN yourself."
        ),
        "stub": (
            "import numpy as np\n\n"
            "def precision_recall_f1(y_true, y_pred):\n"
            "    # Your code here.\n"
            "    pass\n"
        ),
        "reference": (
            "import numpy as np\n\n"
            "def precision_recall_f1(y_true, y_pred):\n"
            "    y_true = np.asarray(y_true)\n"
            "    y_pred = np.asarray(y_pred)\n"
            "    tp = int(np.sum((y_true == 1) & (y_pred == 1)))\n"
            "    fp = int(np.sum((y_true == 0) & (y_pred == 1)))\n"
            "    fn = int(np.sum((y_true == 1) & (y_pred == 0)))\n"
            "    p = tp / (tp + fp) if tp + fp else 0.0\n"
            "    r = tp / (tp + fn) if tp + fn else 0.0\n"
            "    f1 = 2 * p * r / (p + r) if p + r else 0.0\n"
            "    return float(p), float(r), float(f1)\n"
        ),
    },
]

INTRO = (
    "# AI in Practice: Classical ML exercise bank\n\n"
    "Each exercise asks you to implement one function.\n\n"
    "**Rules**\n"
    "- Write your code only inside the cells marked *Your solution* (they have a tag `solution-exNN`). "
    "Do not rename the functions or change their arguments.\n"
    "- Keep the cells with the tags. Do not delete them.\n"
    "- Other cells (text, examples) are for reading only.\n"
    "- Before you submit, clear all outputs (Edit > Clear All Outputs) so the repository stays small.\n\n"
    "**Hints**\n"
    "Open a new issue in this repository with the title `hint exNN L`, for example `hint ex01 1`. "
    "The bot answers with the hint for that level. Levels must be requested in order: 1, then 2, then 3.\n"
)


def build(solved: bool):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells.append(new_markdown_cell(INTRO))
    for ex in EXERCISES:
        nb.cells.append(new_markdown_cell(f"## {ex['title']}\n\n{ex['task']}"))
        code = ex["reference"] if solved else ex["stub"]
        cell = new_code_cell(code)
        cell.metadata["tags"] = [f"solution-{ex['id']}"]
        nb.cells.append(new_markdown_cell("*Your solution:*"))
        nb.cells.append(cell)
    nbformat.validate(nb)
    return nb


if __name__ == "__main__":
    nbformat.write(build(solved=False), "student/hw38_exercise_bank.ipynb")
    nbformat.write(build(solved=True), "teacher/solved_reference.ipynb")
    print("written: student/hw38_exercise_bank.ipynb and teacher/solved_reference.ipynb")
