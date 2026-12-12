"""The notes of a GitHub release: one version's section of CHANGELOG.md.

    python scripts/release_notes.py 0.5.0 [CHANGELOG.md]

CHANGELOG.md is wrapped at about 76 columns. A Markdown file on GitHub joins
the lines of a paragraph, but release notes (like issues and comments) keep
every line break, so the wrapped text would stand in a narrow column. The
lines of each paragraph and list item are joined here; headings, code
blocks, tables and hard breaks (two spaces or a backslash at the end) stay
as they are. Exits with 1 when the version has no section."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")  # a list item starts


def section(text: str, version: str) -> str:
    """The lines under ``## <version>`` up to the next ``## `` heading."""
    out, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.strip() == f"## {version}"
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip("\n")


def unwrap(text: str) -> str:
    """Join the wrapped lines of each paragraph and list item."""
    out: list[str] = []
    joinable = False  # the last line out may take the next one
    fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            fence = not fence
            out.append(line)
            joinable = False
        elif fence or not stripped or stripped.startswith(("#", "|", ">")):
            out.append(line)
            joinable = False
        elif ITEM.match(line) or not joinable:
            out.append(line)
            joinable = not _hard_break(line)
        else:
            out[-1] = f"{out[-1]} {stripped}"
            joinable = not _hard_break(line)
    return "\n".join(out)


def _hard_break(line: str) -> bool:
    return line.endswith(("  ", "\\"))


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    version = argv[0].removeprefix("v")
    path = Path(argv[1] if len(argv) > 1 else "CHANGELOG.md")
    notes = section(path.read_text(encoding="utf-8"), version)
    if not notes.strip():
        print(f"{path} has no section for {version}", file=sys.stderr)
        return 1
    print(unwrap(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
