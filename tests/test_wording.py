"""The wording rule of docs/TERMINOLOGY.md: words of its "Not used" column do
not appear in the repository's text files.

Checked: the words that have no other meaning here, in any form (``duel``,
``duels``, a name with one of them between underscores). Words with an
ordinary engineering meaning (a camera's target, a cache hit, merged tables,
the lock file) are left to the writer; docs/TERMINOLOGY.md lists them.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# A word starts and ends where no letter follows on: an underscore, a digit
# or a hyphen separates words, so ``closure_peak_ms`` holds ``closure``.
_START, _END = r"(?<![A-Za-z])", r"(?![A-Za-z])"

ANY_CASE = re.compile(
    _START + r"(?:duel(?:s|ing|ling|list|lists)?|dogfight(?:s|ing)?|fight(?:s|er|ers|ing)?|"
    r"attackers?|defenders?|victims?|shooters?|designators?|tactical|scissors|tacview|"
    r"closure|engagements?|weapons?|missiles?|reticles?|"
    r"time[-_ ]on[-_ ]target|air[- ]?combat|antenna[- ]train|(?:lead|lag|pure)[- ]pursuit)"
    + _END
    + r"|空戰|纏鬥|格鬥|擊落|敵機|攻擊|鎖定|追擊",
    re.IGNORECASE,
)
# The earlier on-screen words, in capitals only: aim and hit are ordinary words.
CAPITALS = re.compile(_START + r"(?:AIM|HIT|ATA|TGT)" + _END)

# Fixed by the ACMI format: its header line. And the one sentence that names
# the format's viewer (docs/ACMI.md).
FORMAT = re.compile(r"text/acmi/tacview|^Tacview viewer\)")

# The page that names the words, this test, licence texts, names that are not ours.
SKIPPED = (
    re.compile(r"^docs/TERMINOLOGY\.md$"),
    re.compile(r"^tests/test_wording\.py$"),
    re.compile(r"^uv\.lock$"),
    re.compile(r"/fonts/"),
    re.compile(r"px4_topics\.txt$"),
)
# Old names written on purpose, each in its file only: the scene file's old
# keys that still read, and the words a test holds a frozen result of 0.4.1
# to. The text is taken out of a line; the rest of the line is checked.
OLD_NAMES = {
    "src/flight_replay/scene/overlay/config.py": ('"designator": "marker"',),
    "tests/test_scene_config.py": (
        '"designator": marker',
        "[overlay.designator]",
        "overlay.designator (",
    ),
    "tests/test_overlay.py": ('"SCORE_WORD": "AIM", "OPP_WORD": "HIT", "ANGLE_WORD": "ATA"',),
}


def _tracked() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [f for f in out.split("\0") if f]


def _found(text: str, allowed: tuple[str, ...] = ()) -> list[str]:
    text = FORMAT.sub("", text)
    for old in allowed:
        text = text.replace(old, "")
    return [m.group(0) for p in (ANY_CASE, CAPITALS) for m in p.finditer(text)]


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
        allowed = OLD_NAMES.get(name, ())
        for i, line in enumerate(text.split("\n"), 1):
            found += [f"{name}:{i}: {w}" for w in _found(line, allowed)]
    assert not found, f"{len(found)} places use a word docs/TERMINOLOGY.md replaces:\n" + "\n".join(
        found[:60]
    )


@pytest.mark.parametrize(
    "text",
    [
        "a duel of two", "the AIM time", "AIM_WORD", "closure_peak_ms", "time-on-target",
        "make_duel_acmi.py", "lag pursuit", "antenna train angle", "an engagement",
        "# old name: missile", "the fighter's HUD", "FIGHT.acmi", "纏鬥",
    ],
)  # fmt: skip
def test_the_check_finds_the_words(text):
    assert _found(text)


@pytest.mark.parametrize(
    "text",
    [
        "the camera's aim, a cache hit, a flight, merged tables, the lock file",
        "FileType=text/acmi/tacview", "FLIGHT_REPLAY_DATA", "a pursuit game", "angle of attack",
        "the target of the camera", "enclosure", "data", "what it shows",
    ],
)  # fmt: skip
def test_the_check_passes_ordinary_words(text):
    assert not _found(text)
