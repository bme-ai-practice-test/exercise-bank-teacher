import json
import os
import sys

# These tests check the grading pipeline, not the data. Local mode lets them run without the OpenML snapshot.
os.environ.setdefault("ALLOW_BUNDLED", "1")

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "grading"))

import fetch_notebooks  # noqa: E402
import grade_all  # noqa: E402

SOLVED = os.path.join(ROOT, "teacher", "solved_reference.ipynb")
STUDENT = os.path.join(ROOT, "student", "hw38_exercise_bank.ipynb")


def test_exit_codes_map_to_status():
    assert grade_all.status_for(0) == "pass"
    assert grade_all.status_for(1) == "fail"
    assert grade_all.status_for(2) == "invalid"
    assert grade_all.status_for(3) == "timeout"
    assert grade_all.status_for(99) == "error"


def test_only_student_repos_are_selected():
    names = ["aip26-hw38-student02", "exercise-bank-teacher", "aip26-hw38-student01", "exercise-bank-template"]
    assert fetch_notebooks.select_student_repos(names, "aip26-hw38-student") == [
        "aip26-hw38-student01", "aip26-hw38-student02"]


def test_grading_flow_separates_pass_fail_and_missing(tmp_path):
    (tmp_path / "aip26-hw38-student01.ipynb").write_bytes(open(SOLVED, "rb").read())
    (tmp_path / "aip26-hw38-student02.ipynb").write_bytes(open(STUDENT, "rb").read())
    (tmp_path / "index.json").write_text(json.dumps({
        "submitted": ["aip26-hw38-student01", "aip26-hw38-student02"],
        "missing": ["aip26-hw38-student03"],
    }), encoding="utf-8")
    rows = grade_all.build_rows(str(tmp_path), ["ex01"])
    by_repo = {r["repo"]: r["status"] for r in rows}
    assert by_repo == {
        "aip26-hw38-student01": "pass",
        "aip26-hw38-student02": "fail",
        "aip26-hw38-student03": "no_submission",
    }


def test_parse_pytest_counts_and_names():
    out = ("FAILED tests/hidden/test_ex01.py::test_no_nans_left - TypeError: x\n"
           "FAILED tests/hidden/test_ex01.py::test_uses_train_median_only - assert 1\n"
           "2 failed, 1 passed in 0.5s\n")
    passed, failed, names = grade_all.parse_pytest(out)
    assert (passed, failed) == (1, 2)
    assert names == ["test_no_nans_left", "test_uses_train_median_only"]


def test_notebooks_in_repo_are_valid():
    for path in (SOLVED, STUDENT):
        nbformat.validate(nbformat.read(path, as_version=4))
