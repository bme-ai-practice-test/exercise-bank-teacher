"""Builds two notebooks from one source of truth:
- student/hw38_exercise_bank.ipynb : stubs only (goes into the student template repo)
- teacher/solved_reference.ipynb   : reference solutions (teacher only, used to test the grader)
Solution cells are tagged 'solution-exNN'. The grader extracts only those cells."""
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from exercises_data import EXERCISES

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
