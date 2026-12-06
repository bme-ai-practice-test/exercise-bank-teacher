"""Pure logic for the hint bot: parsing requests, enforcing the level order, reading hint files.
No network access here, so this part is fully testable offline."""
import re

LEVELS = (1, 2, 3)
TITLE_RE = re.compile(r"^\s*hint\s+(ex\d{2})\s+([1-9])\s*$", re.IGNORECASE)


def parse_request(title):
    """'hint ex01 2' -> ('ex01', 2). Raises ValueError for anything else."""
    m = TITLE_RE.match(title or "")
    if not m:
        raise ValueError("A cím formátuma: 'hint exNN L' (pl. 'hint ex01 2')")
    level = int(m.group(2))
    if level not in LEVELS:
        raise ValueError("A szint 1, 2 vagy 3 lehet")
    return m.group(1).lower(), level


def highest_level_requested(history, exercise):
    """history: list of dicts with a 'title' key (earlier hint requests in this repo).
    Returns the highest level already requested for this exercise, 0 if none."""
    best = 0
    for item in history:
        try:
            ex, level = parse_request(item.get("title", ""))
        except ValueError:
            continue
        if ex == exercise:
            best = max(best, level)
    return best


def decide(history, exercise, level):
    """('ok', level) if the requested level is allowed, otherwise ('refuse', next_allowed_level).
    The rule: you may ask for level n only after you have requested level n-1 for this exercise."""
    done = highest_level_requested(history, exercise)
    allowed_max = min(done + 1, max(LEVELS))
    if level <= allowed_max:
        return "ok", level
    return "refuse", allowed_max


def parse_hint_file(text):
    """Split a hints markdown file into {level: text} using '## N ...' headings."""
    sections = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^## (\d+)", line)
        if m:
            current = int(m.group(1))
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {lvl: "\n".join(lines).strip() for lvl, lines in sections.items()}


def render_hint_comment(exercise, level, hint_text):
    return (
        f"**Tipp: {exercise}, {level}. szint**\n\n"
        f"{hint_text}\n\n"
        "Ha ez nem elég, nyiss új issue-t a következő szinttel (például `hint "
        f"{exercise} {min(level + 1, max(LEVELS))}`)."
    )


def render_refusal_comment(exercise, requested, allowed):
    return (
        f"Ezt a szintet ({requested}) még nem kérheted. Előbb a {allowed}. szintet kell kérned "
        f"az {exercise} gyakorlathoz. Nyiss új issue-t `hint {exercise} {allowed}` címmel."
    )
