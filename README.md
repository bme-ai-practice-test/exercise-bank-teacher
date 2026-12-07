# AI in Practice, Homework 38: Auto-graded Exercise Bank for Classical ML

**Live page:** [https://bme-ai-practice-test.github.io/exercise-bank-teacher/](https://bme-ai-practice-test.github.io/exercise-bank-teacher/)

## Repositories

| Repository | Visibility | What it is |
|---|---|---|
| [`aip26-hw38-student01`](https://github.com/bme-ai-practice-test/aip26-hw38-student01) | public | The student repository: the notebook, the hint bot, this project page |
| [`exercise-bank-template`](https://github.com/bme-ai-practice-test/exercise-bank-template) | public | The template the student repositories are created from |
| [`exercise-bank-hints`](https://github.com/bme-ai-practice-test/exercise-bank-hints) | public (should be private) | Hint texts, one file per exercise (instructor access only) |
| [`exercise-bank-teacher`](https://github.com/bme-ai-practice-test/exercise-bank-teacher) | public (should be private) | Reference solutions, hidden tests, grader, grading workflow (instructor access only) |

The hint and grading repositories are private, because they contain the hint texts, the reference solutions
and the hidden tests. The links above are for users with instructor access.

# How to use this homework

## For students

1. Open `hw38_exercise_bank.ipynb`. Each exercise has a task description and a code cell tagged `solution-exNN` with a stub.
2. Write your code only inside the tagged cells. Keep the function names and arguments from the stub.
3. Stuck? Open a new issue with the title `hint exNN L`, for example `hint ex01 1`. The bot replies with the hint and closes the issue. Levels must be requested in order: 1, then 2, then 3.
4. Clear all outputs (Edit → Clear All Outputs), commit, and push.

## For the instructor

Grading is run manually from the **Actions** tab of `exercise-bank-teacher`:

1. Open **Actions → grade-all → Run workflow**.
2. Keep the default exercise list (`ex01` to `ex30`), or enter fewer IDs.
3. When the run finishes, open it and read the table in the **Summary**. The same table is in the `results` artifact (`results.csv`, `results.md`).

Each row is one student and one exercise. The status is:

- **pass**: all hidden tests passed.
- **fail**: some tests failed. The `failing tests` column names them.
- **invalid**: syntax error, or no tagged cells.
- **timeout**: the code did not finish within 120 seconds.
- **no_submission**: no notebook in the student's repository.

Grading does not run on its own; run it when you want results.


## Key prompts

The prompts below are a selection from the build sessions, translated into English. Replace them with
your own original prompts before submission, so the log matches what you actually used.

1. "Write a step-by-step plan for homework 38 first. [homework description]"
2. "Create the repo skeleton, and keep the hidden tests out of the student copy."
3. "Make the first three exercises as full packages: a reference solution and hidden tests."
4. "Check whether the wrong solutions fail the tests."
5. "Make the rest of the exercises in the same format."
6. "Make one notebook with three exercises for testing, then extend it to thirty."
7. "Build the hint bot with GitHub issues."
8. "Split the grading into a download step and a grading step, so the token is not visible to student code."
9. "Make the summary readable."
10. "Check everything against the assignment requirements."
11. "Switch the data to OpenML, and write the docs index."


## What had to be fixed by hand

The AI assistant wrote most of the code, but several things were wrong and needed a manual fix.

**Tests and reference solutions**
- A hidden test rejected every scikit-learn import, including the ones the exercise needed. It was narrowed to forbid only `sklearn.metrics`.
- A reference solution used `sklearn.metrics` where the task forbade it. It was rewritten with explicit counts.
- A test file built its imports with a hack (`__import__`). It was rewritten with normal imports.
- The dataset ID was typed from memory and pointed to the wrong OpenML dataset. Datasets are now looked up by name, and the class mapping is checked against the expected counts.

**Grading workflow**
- The install step did not include `pandas`. One test could not import it, so pytest reported no counts, and the grader recorded `fail` with zero results.
- The sparse checkout did not include the `data/` folder, so grading could not find the dataset snapshot.
- A missing snapshot was reported as `fail`, which blamed the students for an infrastructure problem. It is now reported as `infra_error`.
- The first summary put the whole pytest output in one column. It was split into `passed`, `failed` and `failing_tests` columns.

**Hint bot**
- Hint progress was counted by label, but issues opened empty had no label, so a valid level 1 was not counted and level 2 was refused.
- The workflow condition depended on the label, so some issues were skipped. The bot now decides by the title.

**YAML and checks**
- The key `on:` is read as `True` by PyYAML, so a checker looking up `wf["on"]` failed on a valid workflow.
- An unquoted colon in the issue template's description broke its YAML.
- The self-check flagged the checker itself and the setup README for containing the placeholder text. Those files are excluded on purpose.

**Files and folders**
- An old reusable workflow with a `YOUR_ORG` placeholder was still in the project. It was deleted.
- A workflow file was inside a subfolder (`notebook-bank\`) instead of the repository root, so GitHub did not show it. It was moved to the root.

## Lessons for next time.
- Verify before trusting. A test that passes for the wrong reason, or a reference that breaks the task
  rule, is worse than no test.
- Test the whole path end to end early, with a real repository and a second account, instead of testing each
  part alone.