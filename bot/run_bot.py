"""Entry point used by the GitHub Actions workflow. Reads the issue from environment variables,
decides, posts a comment and closes the issue. Uses only the standard library."""
import json
import os
import sys
import urllib.request

from hint_logic import (decide, parse_hint_file, parse_request, render_hint_comment,
                        render_refusal_comment)

API = "https://api.github.com"


def _call(method, url, token, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode() or "null")


def previous_hint_requests(repo, token, current_number):
    issues = _call("GET", f"{API}/repos/{repo}/issues?labels=hint-request&state=all&per_page=100", token)
    return [i for i in issues if "pull_request" not in i and i["number"] != current_number]


def main():
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]
    number = int(os.environ["ISSUE_NUMBER"])
    title = os.environ["ISSUE_TITLE"]
    hints_dir = os.environ.get("HINTS_DIR", "hidden/hints")

    def reply_and_close(body):
        _call("POST", f"{API}/repos/{repo}/issues/{number}/comments", token, {"body": body})
        _call("PATCH", f"{API}/repos/{repo}/issues/{number}", token, {"state": "closed"})

    try:
        exercise, level = parse_request(title)
    except ValueError as e:
        reply_and_close(f"Nem tudtam feldolgozni a kérést: {e}")
        return 0

    history = previous_hint_requests(repo, token, number)
    decision, value = decide(history, exercise, level)
    if decision == "refuse":
        reply_and_close(render_refusal_comment(exercise, level, value))
        return 0

    path = os.path.join(hints_dir, f"{exercise}.md")
    if not os.path.exists(path):
        reply_and_close(f"Nincs tipp a(z) {exercise} gyakorlathoz. Jelezd az oktatónak.")
        return 1
    hints = parse_hint_file(open(path, encoding="utf-8").read())
    if level not in hints:
        reply_and_close(f"A(z) {exercise} gyakorlathoz nincs {level}. szintű tipp. Jelezd az oktatónak.")
        return 1
    reply_and_close(render_hint_comment(exercise, level, hints[level]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
