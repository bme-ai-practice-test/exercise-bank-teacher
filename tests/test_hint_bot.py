import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bot"))
from hint_logic import decide, highest_level_requested, parse_hint_file, parse_request

HINTS = os.path.join(os.path.dirname(__file__), "..", "hints", "ex01.md")


@pytest.mark.parametrize("title,expected", [
    ("hint ex01 1", ("ex01", 1)),
    ("  HINT EX12 3 ", ("ex12", 3)),
])
def test_valid_titles(title, expected):
    assert parse_request(title) == expected


@pytest.mark.parametrize("title", ["hint ex01 4", "hint ex01", "help ex01 1", "hint ex1 1", "", None, "hint ex01 0"])
def test_invalid_titles_raise(title):
    with pytest.raises(ValueError):
        parse_request(title)


def test_first_request_must_be_level_one():
    assert decide([], "ex01", 1) == ("ok", 1)
    assert decide([], "ex01", 2) == ("refuse", 1)
    assert decide([], "ex01", 3) == ("refuse", 1)


def test_levels_unlock_in_order():
    h1 = [{"title": "hint ex01 1"}]
    assert decide(h1, "ex01", 2) == ("ok", 2)
    assert decide(h1, "ex01", 3) == ("refuse", 2)
    h2 = h1 + [{"title": "hint ex01 2"}]
    assert decide(h2, "ex01", 3) == ("ok", 3)


def test_repeating_an_earlier_level_is_allowed():
    h2 = [{"title": "hint ex01 1"}, {"title": "hint ex01 2"}]
    assert decide(h2, "ex01", 1) == ("ok", 1)


def test_progress_is_per_exercise():
    history = [{"title": "hint ex01 1"}, {"title": "hint ex01 2"}]
    assert decide(history, "ex02", 1) == ("ok", 1)
    assert decide(history, "ex02", 2) == ("refuse", 1)


def test_unrelated_issues_are_ignored():
    history = [{"title": "Bug in my notebook"}, {"title": "hint ex01 1"}, {"title": "hint garbage"}]
    assert highest_level_requested(history, "ex01") == 1


def test_hint_file_parsing():
    sections = parse_hint_file(open(HINTS, encoding="utf-8").read())
    assert sorted(sections) == [1, 2, 3]
    assert all(sections[lvl] for lvl in (1, 2, 3))
