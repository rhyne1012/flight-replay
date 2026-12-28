r"""Write a synthetic flight with a slow altimeter as an ACMI file: the example of [overlay.curves].

One aircraft circles while it climbs, levels off, descends and levels off
again. Its file carries the true height above the ground (``AGL``) and a
made-up property, ``Altimeter``: an instrument that follows the true height
with a time constant of three seconds and is written five times a second.
Every number is made up. Run from the repository root:

    uv run python scripts/make_two_values_acmi.py output/two-values.acmi
    uv run flight-replay scene frame --scene examples/scenes/two-values.toml \
        --at 14 --out output/frame.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # the scene's sphere (scene/frames.py)
RATE_HZ = 50
SECONDS = 24.0
SPEED, RADIUS = 22.0, 70.0  # m/s, m
LAG_S = 3.0
G = 9.80665


def simulate() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times, true height and what the slow altimeter reads."""
    t = np.arange(round(SECONDS * RATE_HZ) + 1) / RATE_HZ
    climb = np.interp(t, [3, 4, 9, 10, 13, 14, 18, 19], [0, 5, 5, 0, 0, -4, -4, 0])
    height = 40 + np.cumsum(climb) / RATE_HZ
    reading = np.empty_like(height)
    reading[0] = height[0]
    for k in range(1, len(t)):
        reading[k] = reading[k - 1] + (height[k] - reading[k - 1]) / (LAG_S * RATE_HZ)
    return t, height, reading


def write(path: Path) -> None:
    t, height, reading = simulate()
    turn = SPEED / RADIUS
    bank = math.degrees(math.atan(SPEED * turn / G))
    pitch = np.degrees(np.arcsin(np.gradient(height, t) / SPEED))
    per_m = math.degrees(1 / EARTH_RADIUS_M)
    lines = ["FileType=text/acmi/tacview", "FileVersion=2.2",
             "0,ReferenceTime=2026-01-01T00:00:00Z",
             "0,ReferenceLongitude=0", "0,ReferenceLatitude=0"]  # fmt: skip
    for k, tk in enumerate(t):
        a = turn * tk
        north, east = RADIUS * math.sin(a), RADIUS * (1 - math.cos(a))
        lines.append(f"#{tk:.2f}")
        row = (f"101,T={east * per_m:.9f}|{north * per_m:.9f}|{height[k]:.3f}|{bank:.2f}|"
               f"{pitch[k]:.2f}|{math.degrees(a) % 360:.2f},AGL={height[k]:.3f}")  # fmt: skip
        if k == 0:
            row += ",Name=Example,Type=Air+FixedWing"
        if k % (RATE_HZ // 5) == 0:
            row += f",Altimeter={reading[k]:.3f}"
        lines.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path, help="ACMI file to write")
    write(p.parse_args().out)


if __name__ == "__main__":
    main()
