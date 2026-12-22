"""The wording rule of docs/TERMINOLOGY.md: words of its "Not used" column do
not appear in the repository's text files.

Checked: the words that have no other meaning here. Words with an ordinary
engineering meaning (a camera's target, a cache hit, merged tables, the lock
file) are left to the writer; docs/TERMINOLOGY.md lists them.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

NOT_USED = re.compile(
    r"duel|dogfight|(?<![a-z])fight|attacker|defender|victim|shooter|designator|tactical|"
    r"scissors|tacview|time[ _]on[ _]target|air[- ]?combat|weapon|missile|"
    r"\b(?:AIM|HIT|ATA|TGT)\b|(?i:\bclosure\b)|"
    r"空戰|纏鬥|格鬥|擊落|敵機|攻擊|鎖定|追擊",
    re.IGNORECASE,
)
# Case matters for the four on-screen words; everything else is checked in any case.
UPPER = re.compile(r"\b(?:AIM|HIT|ATA|TGT)\b")

# Fixed by the ACMI format, and the one place that names the format's viewer.
KEPT = re.compile(r"text/acmi/tacview|flight recording format of the\s*$|^Tacview viewer\)")

# The page that names the words, this test, licence texts, and names that are not ours.
SKIPPED = (
    re.compile(r"^docs/TERMINOLOGY\.md$"),
    re.compile(r"^tests/test_wording\.py$"),
    re.compile(r"^uv\.lock$"),
    re.compile(r"/fonts/"),
    re.compile(r"px4_topics\.txt$"),
)
# Lines that state an old name on purpose: the old key names that still read,
# and the words of a past release a test holds a frozen result to.
OLD_NAME = re.compile(r"old name|RENAMED|the words of 0\.4\.1|now [a-z_\".]+\)|is the old name")


def _tracked() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [f for f in out.split("\0") if f]


def _found(text: str) -> list[str]:
    out = []
    for m in NOT_USED.finditer(KEPT.sub("", text)):
        word = m.group(0)
        if word.upper() in ("AIM", "HIT", "ATA", "TGT") and not UPPER.fullmatch(word):
            continue  # aim, hit: ordinary words in lower case
        out.append(word)
    return out


def test_words_not_used():
    found = []
    for name in _tracked():
        if any(p.search(name) for p in SKIPPED):
            continue
        found += [f"{name}: in the file name ({w})" for w in _found(name)]
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue  # pictures, fonts, arrays hold no wording
        for i, line in enumerate(text.split("\n"), 1):
            if OLD_NAME.search(line):
                continue
            found += [f"{name}:{i}: {w}" for w in _found(line)]
    assert not found, f"{len(found)} places use a word docs/TERMINOLOGY.md replaces:\n" + "\n".join(
        found[:60]
    )


def test_the_check_finds_the_words():
    assert _found("a duel of two") == ["duel"]
    assert _found("the AIM time") == ["AIM"]
    assert _found("the camera's aim, a cache hit, a flight, merged tables") == []
    assert _found("FileType=text/acmi/tacview") == []
