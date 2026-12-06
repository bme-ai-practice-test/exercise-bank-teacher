"""Grade one exercise from the notebook.

Usage: python grade_notebook.py <notebook.ipynb> <ex01|ex03|ex13> [tests_dir]

1. Collects the code of all cells tagged solution-<ex>, in notebook order.
2. Checks that it compiles (a clear message for syntax errors).
3. Runs the hidden test file for that exercise against the collected code.
Exit code 0 = all tests passed, 1 = failed, 2 = bad input or syntax error, 3 = timeout, 4 = infrastructure error (no data snapshot).
"""
import os
import subprocess
import sys

import nbformat

TIMEOUT_SECONDS = int(os.environ.get("GRADE_TIMEOUT", "120"))

nb_path, ex = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
tests_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "..", "tests", "hidden")

nb = nbformat.read(nb_path, as_version=4)
parts = [c.source for c in nb.cells
         if c.cell_type == "code" and f"solution-{ex}" in c.metadata.get("tags", [])]
if not parts:
    print(f"No cells tagged solution-{ex} in {nb_path}")
    sys.exit(2)

code = "\n\n".join(parts)
try:
    compile(code, f"solution-{ex}", "exec")
except SyntaxError as e:
    print(f"Syntax error in your {ex} cell: line {e.lineno}: {e.msg}")
    sys.exit(2)

# Infrastructure check: the OpenML snapshot must exist (unless local bundled mode is on).
snapshot_dir = os.path.join(here, "..", "data")
if os.environ.get("ALLOW_BUNDLED") != "1" and not any(f.endswith(".npz") for f in os.listdir(snapshot_dir) if os.path.isdir(snapshot_dir)):
    print("INFRASTRUCTURE ERROR: no OpenML snapshot in data/. Run tools/snapshot_openml.py and commit data/.")
    sys.exit(4)

out_dir = os.path.join(here, "..", "build")
os.makedirs(out_dir, exist_ok=True)
sol_path = os.path.abspath(os.path.join(out_dir, f"solution_{ex}.py"))
with open(sol_path, "w", encoding="utf-8") as f:
    f.write(code)

test_file = os.path.join(tests_dir, f"test_{ex}.py")
env = dict(os.environ, SOLUTION_PATH=sol_path)
try:
    rc = subprocess.run([sys.executable, "-m", "pytest", test_file, "-q", "--no-header", "-p", "no:cacheprovider"],
                        env=env, timeout=TIMEOUT_SECONDS).returncode
except subprocess.TimeoutExpired:
    print(f"Timed out after {TIMEOUT_SECONDS}s (infinite loop?)")
    sys.exit(3)
sys.exit(0 if rc == 0 else 1)
