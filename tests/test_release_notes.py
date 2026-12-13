"""scripts/release_notes.py: a version's changelog section, unwrapped for GitHub."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "release_notes.py"


@pytest.fixture(scope="module")
def rn():
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHANGELOG = """# Changelog

## 0.2.0

Intro sentence that is
wrapped over two lines.

### Fixed

- First item, wrapped
  over two lines.
- Second item.
  - A nested item,
    wrapped.
1. Numbered item
   wrapped.

```
code stays
as it is
```

| a | b |
| - | - |

Hard break here<two spaces>
next line, and here\\
the last.

## 0.1.0

- Older.
""".replace("<two spaces>", "  ")


def test_paragraphs_and_items_are_joined_the_rest_kept(rn):
    notes = rn.unwrap(rn.section(CHANGELOG, "0.2.0"))
    assert notes.splitlines() == [
        "Intro sentence that is wrapped over two lines.",
        "",
        "### Fixed",
        "",
        "- First item, wrapped over two lines.",
        "- Second item.",
        "  - A nested item, wrapped.",
        "1. Numbered item wrapped.",
        "",
        "```",
        "code stays",
        "as it is",
        "```",
        "",
        "| a | b |",
        "| - | - |",
        "",
        "Hard break here  ",
        "next line, and here\\",
        "the last.",
    ]


def test_section_stops_at_the_next_version(rn):
    assert rn.section(CHANGELOG, "0.1.0") == "- Older."
    assert rn.section(CHANGELOG, "9.9.9") == ""


def test_command_line(rn, tmp_path, capsys):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(CHANGELOG)
    assert rn.main(["v0.2.0", str(path)]) == 0
    assert capsys.readouterr().out.startswith("Intro sentence that is wrapped over two lines.\n")
    assert rn.main(["0.3.0", str(path)]) == 1
    assert "no section for 0.3.0" in capsys.readouterr().err


def test_every_released_section_keeps_its_words_and_loses_its_wraps(rn):
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = re.findall(r"^## (\d+\.\d+\.\d+)$", text, re.M)
    assert versions
    for v in versions:
        before = rn.section(text, v)
        after = rn.unwrap(before)
        assert after.split() == before.split(), v
        for line in after.splitlines():
            # every line left is a paragraph, an item, a heading or a blank
            assert not line.startswith("  ") or rn.ITEM.match(line), (v, line)
