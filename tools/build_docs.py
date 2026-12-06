"""Generates docs/index.html for the student repo (GitHub Pages serves the docs/ folder).
Usage: python tools/build_docs.py <output_path>
Only links to things students can see (the student repo and its notebook)."""
import html
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from exercises_data import EXERCISES  # noqa: E402

REPO = "https://github.com/bme-ai-practice-test/aip26-hw38-student01"
PAGES = "https://bme-ai-practice-test.github.io/aip26-hw38-student01/"


def main(out_path):
    rows = "\n".join(
        f"<tr><td>{html.escape(e['id'])}</td><td>{html.escape(e['title'].split(': ', 1)[-1])}</td></tr>"
        for e in EXERCISES)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI in Practice, HW38: Auto-graded exercise bank for classical ML</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 880px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; color: #1a1a1a; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #ddd; }}
code {{ background: #f3f3f3; padding: .1rem .3rem; border-radius: 4px; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #121212; color: #eee; }} code {{ background: #222; }} th, td {{ border-color: #333; }} a {{ color: #8ab4f8; }} }}
</style></head><body>
<h1>Auto-graded exercise bank for classical ML</h1>
<p><strong>AI in Practice, BME MSc 2026, homework #38.</strong> Deadline: 7 December 2026.</p>

<h2>What this is</h2>
<p>A set of 30 scikit-learn exercises in one Jupyter notebook. Each exercise asks for one function.
A hidden test suite decides whether it is correct. Students get staged hints through GitHub issues.</p>

<h2>Links</h2>
<ul>
<li><a href="{REPO}">Repository</a></li>
<li><a href="{REPO}/blob/main/hw38_exercise_bank.ipynb">The notebook (start here)</a></li>
<li><a href="{REPO}/blob/main/README.md">README</a></li>
</ul>

<h2>Data</h2>
<p>The assignment lists <a href="https://www.openml.org">OpenML</a> as the data source. The exercises
use OpenML datasets, loaded from a snapshot taken once, so every grading run sees identical data.
The datasets are the Wisconsin breast cancer diagnostic data (WDBC) and the wine recognition data.</p>

<h2>How to get a hint</h2>
<p>Open a new issue in the repository with the title <code>hint exNN L</code>, for example
<code>hint ex01 1</code>. The level <code>L</code> is 1, 2, or 3, and levels must be requested in order.
The bot replies with the hint and closes the issue. Only repository members and collaborators get replies.</p>

<h2>Exercises</h2>
<table><thead><tr><th>ID</th><th>Exercise</th></tr></thead><tbody>
{rows}
</tbody></table>

<h2>Grading</h2>
<p>Your notebook is run against hidden tests. Each exercise is reported as <em>pass</em>, <em>fail</em>,
<em>invalid</em> (syntax error or no solution cells), or <em>timeout</em>. Only the cells tagged
<code>solution-exNN</code> are graded.</p>

<p><a href="{PAGES}">{PAGES}</a></p>
</body></html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/index.html")
