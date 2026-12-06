import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bot"))
import run_bot  # noqa: E402


class FakeGitHub:
    """Records every API call and returns a fixed issue history."""
    def __init__(self, history):
        self.history = history
        self.calls = []

    def __call__(self, method, url, token, payload=None):
        self.calls.append((method, url, payload))
        if method == "GET":
            return self.history
        return {}


def run(monkeypatch, title, history):
    fake = FakeGitHub(history)
    monkeypatch.setattr(run_bot, "_call", fake)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/student-ex")
    monkeypatch.setenv("ISSUE_NUMBER", "7")
    monkeypatch.setenv("ISSUE_TITLE", title)
    monkeypatch.setenv("HINTS_DIR", os.path.join(HERE, "..", "hints"))
    code = run_bot.main()
    return code, fake


def comment_body(fake):
    posts = [c for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 1
    return posts[0][2]["body"]


def test_level_one_is_answered_and_issue_closed(monkeypatch):
    code, fake = run(monkeypatch, "hint ex01 1", [])
    assert code == 0
    assert "1. szint" in comment_body(fake)
    assert ("PATCH", "https://api.github.com/repos/org/student-ex/issues/7", {"state": "closed"}) in fake.calls


def test_level_three_refused_without_earlier_levels(monkeypatch):
    code, fake = run(monkeypatch, "hint ex01 3", [])
    assert code == 0
    assert "1. szint" in comment_body(fake) or "Előbb a 1." in comment_body(fake)
    assert "Előbb a 1." in comment_body(fake)


def test_level_two_allowed_after_level_one(monkeypatch):
    history = [{"number": 3, "title": "hint ex01 1"}]
    code, fake = run(monkeypatch, "hint ex01 2", history)
    assert "2. szint" in comment_body(fake)


def test_current_issue_is_not_counted_as_history(monkeypatch):
    history = [{"number": 7, "title": "hint ex01 3"}]   # the same issue being processed
    code, fake = run(monkeypatch, "hint ex01 2", history)
    assert "Előbb a 1." in comment_body(fake)


def test_pull_requests_are_not_counted(monkeypatch):
    history = [{"number": 3, "title": "hint ex01 1", "pull_request": {}}]
    code, fake = run(monkeypatch, "hint ex01 2", history)
    assert "Előbb a 1." in comment_body(fake)


def test_bad_title_gets_helpful_reply(monkeypatch):
    code, fake = run(monkeypatch, "help me please", [])
    assert "Nem tudtam feldolgozni" in comment_body(fake)
