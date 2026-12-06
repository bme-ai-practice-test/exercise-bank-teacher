"""End-to-end self-check of the whole exercise system (local files only).

Usage:
  python tools/check_all.py [--teacher DIR] [--student DIR] [--hint-bot DIR] [--quick]

--teacher   the teacher repo (default: this project folder)
--student   the student template repo folder (optional, adds template checks)
--hint-bot  the hint-bot folder with bot/ and hints/ (optional, adds hint checks)
--quick     skip the 60 full grading runs (stub fails / reference passes)

Checks what can be checked locally. It cannot see GitHub settings (secrets, Classroom,
collaborator access, Pages). Those are listed at the end as manual checks.
Exit code: 0 if no FAIL, 1 otherwise.
"""
import argparse
import glob
import json
import os
import py_compile
import re
import subprocess
import sys

import nbformat
import yaml

EX = [f"ex{i:02d}" for i in range(1, 31)]
results = []  # (name, status, detail)


def rec(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))


def skip(name, why):
    results.append((name, "SKIP", why))


def run(cmd, cwd=None, env=None):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def check_teacher(t):
    needed = ["grading/grade_notebook.py", "grading/grade_all.py", "grading/fetch_notebooks.py",
              "build_notebooks.py", "exercises_data.py", "teacher/solved_reference.ipynb",
              ".github/workflows/grade.yml"]
    missing = [p for p in needed if not os.path.exists(os.path.join(t, p))]
    rec("teacher: required files", not missing, f"missing: {missing}" if missing else "all present")

    hidden = [f"tests/hidden/test_{e}.py" for e in EX if not os.path.exists(os.path.join(t, f"tests/hidden/test_{e}.py"))]
    rec("teacher: 30 hidden test files", not hidden, f"missing: {hidden}" if hidden else "30/30")

    bad_compile = []
    for f in glob.glob(os.path.join(t, "**", "*.py"), recursive=True):
        try:
            py_compile.compile(f, doraise=True)
        except py_compile.PyCompileError as e:
            bad_compile.append(os.path.relpath(f, t))
    rec("teacher: all python files compile", not bad_compile, f"broken: {bad_compile}" if bad_compile else "")

    wf_path = os.path.join(t, ".github/workflows/grade.yml")
    if os.path.exists(wf_path):
        try:
            wf = yaml.safe_load(open(wf_path, encoding="utf-8"))
            text = open(wf_path, encoding="utf-8").read()
            rec("teacher: grade.yml is valid YAML", True)
            rec("teacher: grade.yml installs pandas", "pandas" in text and "pip install" in text)
            trigger = wf.get("on", wf.get(True))  # PyYAML reads the key `on` as boolean True
            default = trigger["workflow_dispatch"]["inputs"]["exercises"]["default"]
            rec("teacher: grade.yml default covers ex01..ex30", all(e in default.split() for e in EX),
                f"{len(default.split())} ids")
            rec("teacher: grade.yml checkout excludes teacher/ (sparse)", "sparse-checkout" in text and "teacher" not in text.split("sparse-checkout")[1][:80])
        except Exception as e:
            rec("teacher: grade.yml is valid YAML", False, str(e))

    nb_path = os.path.join(t, "teacher/solved_reference.ipynb")
    if os.path.exists(nb_path):
        nb = nbformat.read(nb_path, as_version=4)
        tags = [x for c in nb.cells for x in c.metadata.get("tags", [])]
        rec("teacher: reference notebook has 30 tagged cells", len(tags) == 30, f"{len(tags)} cells")


def check_student_notebook(path):
    if not os.path.exists(path):
        rec("notebook: file exists", False, path)
        return
    nb = nbformat.read(path, as_version=4)
    try:
        nbformat.validate(nb)
        rec("notebook: valid nbformat", True)
    except Exception as e:
        rec("notebook: valid nbformat", False, str(e)[:120])
    tagged = [c for c in nb.cells if c.cell_type == "code" and any(t.startswith("solution-") for t in c.metadata.get("tags", []))]
    ids = sorted(t for c in tagged for t in c.metadata["tags"] if t.startswith("solution-"))
    rec("notebook: 30 solution cells, ex01..ex30", ids == sorted(f"solution-{e}" for e in EX), f"{len(ids)} cells")
    not_stub = [c.metadata["tags"][0] for c in tagged if not re.search(r"^\s*pass\s*$", c.source, re.M)]
    rec("notebook: solution cells are stubs (contain 'pass')", not not_stub,
        f"not stubs: {not_stub}" if not_stub else "")


def check_grading(t, quick):
    env = dict(os.environ)
    r = run([sys.executable, "-m", "pytest", "tests/grading", "-q", "-p", "no:cacheprovider"], cwd=t, env=env)
    rec("teacher: grading pipeline tests", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
    if quick:
        skip("teacher: 30 stub fails / 30 reference passes", "--quick")
        return
    nb_s = os.path.join(t, "student/hw38_exercise_bank.ipynb")
    nb_r = os.path.join(t, "teacher/solved_reference.ipynb")
    stub_bad, ref_bad = [], []
    for e in EX:
        rc = run([sys.executable, "grading/grade_notebook.py", nb_s, e], cwd=t).returncode
        if rc != 1:
            stub_bad.append(f"{e}(rc={rc})")
        rc = run([sys.executable, "grading/grade_notebook.py", nb_r, e], cwd=t).returncode
        if rc != 0:
            ref_bad.append(f"{e}(rc={rc})")
    rec("grading: all 30 stubs FAIL", not stub_bad, f"unexpected: {stub_bad}" if stub_bad else "30/30")
    rec("grading: all 30 references PASS", not ref_bad, f"failing: {ref_bad}" if ref_bad else "30/30")
    for d in ("build",):
        for f in glob.glob(os.path.join(t, d, "solution_*.py")):
            os.remove(f)


def check_hints(hb):
    hints_dir = os.path.join(hb, "hints")
    sys.path.insert(0, os.path.join(hb, "bot"))
    try:
        from hint_logic import parse_hint_file
    except Exception as e:
        rec("hint-bot: hint_logic importable", False, str(e))
        return
    missing, broken = [], []
    for e in EX:
        p = os.path.join(hints_dir, f"{e}.md")
        if not os.path.exists(p):
            missing.append(e)
            continue
        sec = parse_hint_file(open(p, encoding="utf-8").read())
        if sorted(sec) != [1, 2, 3] or not all(sec.values()):
            broken.append(e)
    rec("hint-bot: hint file for each exercise", not missing, f"missing: {missing}" if missing else "30/30")
    rec("hint-bot: each hint file has levels 1, 2, 3", not broken, f"broken: {broken}" if broken else "")
    tests = os.path.join(hb, "tests")
    if os.path.isdir(tests):
        r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=tests)
        rec("hint-bot: bot tests", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
    else:
        skip("hint-bot: bot tests", "no tests/ folder in hint-bot")


def check_student(s):
    nb = os.path.join(s, "hw38_exercise_bank.ipynb")
    check_student_notebook(nb)
    forbidden = ["instructor", "tests", "grading", "teacher", "solved_reference.ipynb", "build_notebooks.py",
                 "exercises_data.py", "token.txt"]
    present = [f for f in forbidden if os.path.exists(os.path.join(s, f))]
    rec("student: no teacher-only files", not present, f"found: {present}" if present else "")
    rec("student: hints workflow present", os.path.exists(os.path.join(s, ".github/workflows/hints.yml")))
    rec("student: hint-bot code present", os.path.exists(os.path.join(s, ".github/hint-bot/run_bot.py")))
    rec("student: hint request template present", os.path.exists(os.path.join(s, ".github/ISSUE_TEMPLATE/hint.yml")))
    p = os.path.join(s, ".github/workflows/hints.yml")
    if os.path.exists(p):
        try:
            yaml.safe_load(open(p, encoding="utf-8"))
            rec("student: hints.yml is valid YAML", True)
        except Exception as e:
            rec("student: hints.yml is valid YAML", False, str(e))


def scan_placeholders_and_secrets(folders):
    ph, secrets = [], []
    pat = re.compile(r"(github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{20,})")
    for d in folders:
        if not d or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            if "__pycache__" in root or ".git" in root.split(os.sep):
                continue
            for f in files:
                path = os.path.join(root, f)
                try:
                    text = open(path, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                # The checker itself and the setup README legitimately contain the placeholder text.
                if f in ("check_all.py", "README.md"):
                    continue
                if "YOUR_ORG" in text or "YOUR_USER" in text:
                    ph.append(os.path.relpath(path, d))
                if pat.search(text):
                    secrets.append(os.path.relpath(path, d))
    rec("scan: no placeholders (YOUR_ORG / YOUR_USER) left", not ph, f"in: {ph}" if ph else "")
    rec("scan: no token-looking strings in files", not secrets, f"in: {secrets}" if secrets else "")


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--teacher", default=here)
    ap.add_argument("--student", default=None)
    ap.add_argument("--hint-bot", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    check_teacher(a.teacher)
    check_grading(a.teacher, a.quick)
    if a.hint_bot:
        check_hints(a.hint_bot)
    else:
        skip("hint-bot checks", "pass --hint-bot DIR")
    if a.student:
        check_student(a.student)
    else:
        skip("student template checks", "pass --student DIR")
    scan_placeholders_and_secrets([a.teacher, a.student, a.hint_bot])

    width = max(len(n) for n, _, _ in results)
    for name, status, detail in results:
        print(f"[{status}] {name.ljust(width)}  {detail}")
    fails = [r for r in results if r[1] == "FAIL"]
    print()
    print(f"{len(results) - len(fails)} passed/skipped, {len(fails)} FAIL")
    print("\nManual checks (not visible from local files):")
    for m in ["GRADE_TOKEN secret exists in exercise-bank-teacher",
              "grade-all runs and shows the summary",
              "Classroom assignment: visibility Public, template = exercise-bank-template",
              "Repo prefix matches REPO_PREFIX in grade.yml (aip26-hw38-student)",
              "Hint bot answers a collaborator's 'hint ex01 1' issue and ignores a stranger's",
              "Tester account gets a full grade run on a real submission"]:
        print(f"  [ ] {m}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
