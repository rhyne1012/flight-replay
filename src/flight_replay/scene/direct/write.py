"""Writing a plan's shots into a scene file, in place of its own."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Sequence
from pathlib import Path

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
    """``[[shot]]`` tables for ``shots``, each after its note as a comment."""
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
            if s.clock != "flight":
                out.append(f'blend_clock = "{s.clock}"')
            if not s.keep:
                out.append("blend_keep = false")
        out.append("")
    return "\n".join(out)


def moment_tables(tempos: Sequence[dict], holds: Sequence[dict]) -> str:
    """``[[tempo]]`` and ``[[hold]]`` tables for the dicts of ``finish.moments``."""
    out = []
    for name, rows in (("tempo", tempos), ("hold", holds)):
        for row in rows:
            out.append(f"[[{name}]]")
            out += [f"{k} = {_value(float(v))}" for k, v in row.items()]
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


_TABLE = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(#.*)?$")
_PATH = re.compile(r"""^(\s*)(input|file)(\s*=\s*)("(?:[^"\\]|\\.)*"|'[^']*')(.*)$""")


def rebase(text: str, base: Path) -> str:
    """``text`` (a scene file whose relative paths are relative to ``base``)
    with the ACMI ``input`` and each ``[models.NAME] file`` made absolute,
    so the file can be written elsewhere."""
    out = []
    table = ""
    for line in text.splitlines():
        m = _TABLE.match(line)
        if m and not line.lstrip().startswith("[["):
            table = m.group(1)
        elif line.lstrip().startswith("[["):
            table = "[[" + line.strip()
        p = _PATH.match(line)
        if p is not None:
            indent, key, eq, quoted, rest = p.groups()
            value = tomllib.loads(f"v = {quoted}")["v"]
            top = key == "input" and table == ""
            model = key == "file" and table.startswith("models.")
            if (top or model) and value and not Path(value).is_absolute():
                line = f"{indent}{key}{eq}{_value(str((base / value).resolve()))}{rest}"
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def check_shot_form(text: str) -> None:
    """Refuse a scene file whose shots are not ``[[shot]]`` tables (an inline
    array ``shot = [...]``): only those can be replaced in place."""
    data = tomllib.loads(text)
    shots = data.get("shot", [])
    headers = sum(1 for line in text.splitlines() if _SHOT.match(line))
    if ("shot" in data and headers == 0) or len(shots) != headers:
        raise ValueError(
            "the scene file gives its shots as an inline array; write them as [[shot]] "
            "tables (or leave them out) so they can be replaced"
        )
