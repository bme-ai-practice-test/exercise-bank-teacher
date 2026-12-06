"""Step 2 (no secrets): grade every downloaded submission with grade_notebook.py.
Usage: python grading/grade_all.py <submissions_dir> <ex01> [<ex03> ...]
Writes results.csv in the current directory. Student code runs here, so this step must not
have GRADE_TOKEN in its environment."""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = {0: "pass", 1: "fail", 2: "invalid", 3: "timeout"}


def status_for(returncode):
    return STATUS.get(returncode, "error")


def grade_one(nb_path, ex, timeout=180):
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "grade_notebook.py"), nb_path, ex],
                           capture_output=True, text=True, timeout=timeout)
        return status_for(r.returncode), (r.stdout + r.stderr).strip()[-300:]
    except subprocess.TimeoutExpired:
        return "timeout", "outer timeout"


def build_rows(sub_dir, exercises):
    with open(os.path.join(sub_dir, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    rows = []
    for repo in index["submitted"]:
        nb = os.path.join(sub_dir, f"{repo}.ipynb")
        for ex in exercises:
            status, detail = grade_one(nb, ex)
            rows.append({"repo": repo, "exercise": ex, "status": status,
                         "detail": detail.replace("\n", " | ")})
    for repo in index["missing"]:
        for ex in exercises:
            rows.append({"repo": repo, "exercise": ex, "status": "no_submission",
                         "detail": "notebook not found in repo"})
    return rows


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    rows = build_rows(argv[1], argv[2:])
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["repo", "exercise", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    print(f"graded {len(rows)} rows -> results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
