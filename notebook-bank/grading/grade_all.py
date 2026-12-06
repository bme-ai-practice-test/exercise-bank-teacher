"""Step 2 (no secrets): grade every downloaded submission with grade_notebook.py.
Usage: python grading/grade_all.py <submissions_dir> <ex01> [<ex03> ...]
Writes results.csv and results.md in the current directory, and the Markdown table to the
GitHub step summary when running in Actions. Student code runs here, so this step must not
have GRADE_TOKEN in its environment."""
import csv
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = {0: "pass", 1: "fail", 2: "invalid", 3: "timeout", 4: "infra_error"}
FIELDS = ["repo", "exercise", "status", "passed", "failed", "failing_tests", "message"]


def status_for(returncode):
    return STATUS.get(returncode, "error")


def parse_pytest(output):
    """Counts and failing test names from pytest -q output."""
    m_pass = re.search(r"(\d+) passed", output)
    m_fail = re.search(r"(\d+) failed", output)
    passed = int(m_pass.group(1)) if m_pass else 0
    failed = int(m_fail.group(1)) if m_fail else 0
    names = []
    for line in output.splitlines():
        if line.startswith("FAILED "):
            test = line[len("FAILED "):].split(" - ")[0]
            names.append(test.split("::", 1)[-1])
    return passed, failed, names


def grade_one(nb_path, ex, timeout=180):
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "grade_notebook.py"), nb_path, ex],
                           capture_output=True, text=True, timeout=timeout)
        output = r.stdout + r.stderr
        status = status_for(r.returncode)
    except subprocess.TimeoutExpired:
        return "timeout", 0, 0, [], "outer timeout"
    passed, failed, names = parse_pytest(output)
    message = ""
    if status in ("invalid", "timeout") or (status == "error"):
        message = next((ln.strip() for ln in output.splitlines() if ln.strip()), "")
    return status, passed, failed, names, message


def build_rows(sub_dir, exercises):
    with open(os.path.join(sub_dir, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    rows = []
    for repo in index["submitted"]:
        nb = os.path.join(sub_dir, f"{repo}.ipynb")
        for ex in exercises:
            status, passed, failed, names, message = grade_one(nb, ex)
            rows.append({"repo": repo, "exercise": ex, "status": status, "passed": passed,
                         "failed": failed, "failing_tests": "; ".join(names), "message": message})
    for repo in index["missing"]:
        for ex in exercises:
            rows.append({"repo": repo, "exercise": ex, "status": "no_submission", "passed": 0,
                         "failed": 0, "failing_tests": "", "message": "notebook not found in repo"})
    return rows


def write_markdown(rows, path):
    lines = ["| repo | exercise | status | passed | failed | failing tests | message |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        failing = r["failing_tests"].replace("; ", "<br>")
        lines.append(f"| {r['repo']} | {r['exercise']} | **{r['status']}** | {r['passed']} | "
                     f"{r['failed']} | {failing} | {r['message']} |")
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Grading results\n\n" + text)
    return text


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    rows = build_rows(argv[1], argv[2:])
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_markdown(rows, "results.md")
    print(f"graded {len(rows)} rows -> results.csv, results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
