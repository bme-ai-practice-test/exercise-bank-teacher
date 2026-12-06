# Teacher repo: exercise-bank-teacher (PRIVATE)

Contents of this repo:
- `teacher/solved_reference.ipynb`: reference solutions (never share)
- `tests/hidden/`: hidden tests, run only by the grader (they need SOLUTION_PATH)
- `tests/grading/`: tests of the grading pipeline itself (no network)
- `grading/fetch_notebooks.py`: step 1 of the workflow, downloads notebooks (uses GRADE_TOKEN)
- `grading/grade_all.py` + `grading/grade_notebook.py`: step 2, grades without any secret
- `build_notebooks.py`: generates student and teacher notebooks from one source
- `.github/workflows/grade.yml`: manual grading run (Actions -> grade-all -> Run workflow)

## Setup
1. Repo secret or org secret `GRADE_TOKEN`: a fine-grained token, Contents read-only, access to
   the student repos (and this repo). Do NOT reuse the hint-bot token.
2. Run the workflow with the exercises you want, e.g. `ex01 ex03 ex13`.
3. Download the `results` artifact (results.csv: repo, exercise, status, detail).

## Local tests
    python -m pytest tests/grading -q

## Statuses
pass, fail, invalid (syntax error), timeout, no_submission, error.

## Limits (read before relying on this)
- The grader runs student code on a GitHub runner. Step 2 has no secret in its environment, and the
  reference solutions are not checked out, but the hidden test files are on disk during grading. A student
  who deliberately writes code that reads them could see the tests. This protects against accidents, not
  against a determined attacker. For real hardening, grade on a separate, locked-down service.
- Each student notebook is graded in sequence, in the same runner.
