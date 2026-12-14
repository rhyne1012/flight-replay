"""Writing a plan's shots into a scene file, in place of its own."""

from __future__ import annotations

import re
from collections.abc import Sequence

from flight_replay.scene.camera import Shot

_HEADER = re.compile(r"^\s*\[")
_SHOT = re.compile(r"^\s*\[\[\s*shot\s*\]\]")


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{round(v, 3):g}"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    return str(v)


def shot_tables(shots: Sequence[Shot], notes: Sequence[str] = ()) -> str:
    """``[[shot]]`` tables for ``shots`` (cuts), each after its note as a comment."""
    out = []
    for k, s in enumerate(shots):
        if k < len(notes) and notes[k]:
            out.append(f"# {notes[k]}")
        out.append("[[shot]]")
        out.append(f"from = {_value(float(s.start))}")
        out.append(f'camera = "{s.camera.name}"')
        options = s.camera.model_dump(by_alias=True, exclude_defaults=True)
        for key, v in options.items():
            out.append(f"{key} = {_value(v)}")
        if s.blend > 0:
            out.append(f"blend = {_value(float(s.blend))}")
        out.append("")
    return "\n".join(out)


def replace_shots(text: str, tables: str, header: str = "") -> str:
    """``text`` (a scene file) with its ``[[shot]]`` tables taken out and
    ``tables`` put where the first one was (at the end if it had none),
    after ``header`` (comment lines)."""
    lines = text.splitlines()
    kept: list[str] = []
    at = None
    skipping = False
    for line in lines:
        if _SHOT.match(line):
            skipping = True
            if at is None:
                at = len(kept)
            continue
        if skipping and _HEADER.match(line):
            skipping = False
        if not skipping:
            kept.append(line)
    block = ([header.rstrip()] if header else []) + tables.rstrip().splitlines() + [""]
    if at is None:
        if kept and kept[-1].strip():
            kept.append("")
        kept += block
    else:
        kept[at:at] = block
    return "\n".join(kept).rstrip() + "\n"
