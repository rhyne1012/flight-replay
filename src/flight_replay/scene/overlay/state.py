"""What each aircraft's block says at a time: held readouts and scoring states.

States follow the flight-deck colour meanings (FAA AC 25-11B): green is an
active state (this aircraft scores now), amber a caution (the opponent
scores on this aircraft now), a white box a changed state (won). Nothing
flashes. Colour is never the only cue: scoring also shows as a growing SCORE
time and the marker square, being scored on as a growing OPP
time.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.overlay import look as looks
from flight_replay.scene.overlay.hold import Held, counter
from flight_replay.scene.overlay.measure import FT_M, KMH_MS, KT_MS, Measures, _interp

RGBA = tuple[int, int, int, int]
# One green, two shades (2026-12-14, with the cone's): the fill and the text on a plate.
GREEN: RGBA = (0x40, 0xC8, 0x78, 255)  # active: rules and fills, as the scoring cone
GREEN_TEXT: RGBA = (0x80, 0xF0, 0xAE, 255)  # the same green, lighter, for text on a dark plate
AMBER: RGBA = (255, 190, 0, 255)  # caution, as the HUD's; far yellower and lighter than vermillion
WHITE: RGBA = (255, 255, 255, 255)
MINUS = "\u2212"  # the true minus sign


@dataclass(frozen=True)
class CraftState:
    """Scoring state of one aircraft of the game at one time."""

    scoring: bool  # it scores now and has not yet won
    won: bool  # its scoring time has reached the winning time
    scored_on: bool  # the opponent scores on it now and has not yet won: time against it grows
    score: float  # own scoring time as shown, s
    against: float  # the opponent's scoring time (time against this aircraft) as shown, s
    in_zone: bool = False  # the opponent is in its zone now, won or not (marker square)


def craft_state(scoring: bool, won: bool, opp_scoring: bool, opp_won: bool, score, against):
    """The state from the raw flags: after a win the colours stop (scoring
    and being scored on end), the marker stays while the zone holds."""
    return CraftState(
        scoring and not won, won, opp_scoring and not opp_won, score, against, scoring
    )


def bar_colors(state: CraftState | None, identity: RGBA) -> list[RGBA]:
    """Colours of the identity bar, top to bottom: green while scoring, amber
    while being scored on, both (split) when both, else the identity colour."""
    if state is None:
        return [identity]
    colors = []
    if state.scoring:
        colors.append(GREEN)
    if state.scored_on:
        colors.append(AMBER)
    return colors or [identity]


@dataclass(frozen=True)
class Units:
    speed: tuple[float, str]  # metres per second per shown unit, label
    height: tuple[float, str]
    range: tuple[float, str]
    speed_step: float
    height_step: float
    range_step: float


SPEEDS = {"kt": (KT_MS, "KT"), "km/h": (KMH_MS, "KM/H"), "m/s": (1.0, "M/S")}


def units(system: str, range_unit: str, speed_unit: str = "auto") -> Units:
    """The first unit set: ``system`` (aviation or metric) for height, the
    range in ``range_unit`` and speed and closing speed in ``speed_unit`` (auto:
    the system's, m/s or kt)."""
    if system == "metric":
        speed, height, s_step, h_step = SPEEDS["m/s"], (1.0, "M"), 1.0, 1.0
    else:
        speed, height, s_step, h_step = SPEEDS["kt"], (FT_M, "FT"), 1.0, 5.0
    if speed_unit != "auto":
        speed = SPEEDS[speed_unit]
    rng, r_step = ((FT_M, "FT"), 5.0) if range_unit == "ft" else ((1.0, "M"), 1.0)
    return Units(speed, height, rng, s_step, h_step, r_step)


def second_units(system: str, first: str) -> Units | None:
    """Units of the values shown small under each value of the strip: auto is
    the other system than the first (metric in m/s and m under aviation, kt
    and ft under metric), in lower case as secondary text; none: no second
    value."""
    if system == "auto":
        system = "aviation" if first == "metric" else "metric"
    if system == "none":
        return None
    if system == "metric":
        return Units((1.0, "m/s"), (1.0, "m"), (1.0, "m"), 1.0, 1.0, 1.0)
    return Units((KT_MS, "kt"), (FT_M, "ft"), (FT_M, "ft"), 1.0, 5.0, 5.0)


def lower_case(u: Units) -> Units:
    """``u`` with its unit labels in lower case ([overlay] case = "mixed")."""
    return dataclasses.replace(
        u, speed=(u.speed[0], u.speed[1].lower()), height=(u.height[0], u.height[1].lower()),
        range=(u.range[0], u.range[1].lower()),
    )  # fmt: skip


def signed(v: float) -> str:
    """+3, 0, or 3 after a true minus sign (U+2212)."""
    if not math.isfinite(v):
        return "--"
    r = round(v)
    if r == 0:
        return "0"
    return ("+" if r > 0 else MINUS) + f"{abs(r):d}"


def decimal(v: float, digits: int = 1) -> str:
    if not math.isfinite(v):
        return "--"
    text = f"{abs(v):.{digits}f}"
    return (MINUS + text) if v < 0 and float(text) != 0 else text


def whole(v: float) -> str:
    """The value rounded to a whole number, a negative one after the true
    minus sign (U+2212) as decimal() and signed() write it; never a minus
    zero."""
    if not math.isfinite(v):
        return "--"
    r = round(v)
    return (MINUS if r < 0 else "") + f"{abs(r):d}"


class Readouts:
    """Held, formatted readouts of every aircraft and of the game."""

    def __init__(self, m: Measures, u: Units, rate: float = 4.0, tempo=None,
                 mixed: bool = False) -> None:  # fmt: skip
        """``tempo``: the clip's ``TimeMap``. Digits change on ticks of pace
        (video time at the normal rate), so they keep their pace in slow
        motion; each tick reads the flight at its pace. The ``field``,
        ``range_text`` and ``closing_text`` times are paces; ``state``'s a
        flight time."""
        self.m = m
        self.u = u
        self.mixed = mixed  # g and Angle, not G and ANGLE ([overlay] case)
        dur = float(m.t[-1])
        flight = (lambda p: p) if tempo is None or tempo.identity else tempo.flight
        if tempo is not None and not tempo.identity:
            dur = tempo.pace(dur, "right")
        if tempo is not None:
            rate = rate / tempo.speed  # per second of video -> per second of pace

        def held(series, scale, step, fast=4.0):
            return Held(lambda ps: _interp(flight(ps), m.t, series) / scale, dur, step,
                        rate=rate, fast=fast)  # fmt: skip

        k = len(m.crafts)
        self.speed = [held(m.speed[i], u.speed[0], u.speed_step) for i in range(k)]
        self.height = [held(m.height[i], u.height[0], u.height_step) for i in range(k)]
        self.g = [held(m.g[i], 1.0, 0.1) for i in range(k)]
        self.off = [held(m.off[i], 1.0, 1.0) for i in range(k)]
        self.range = held(m.range, u.range[0], u.range_step)
        self.closing = held(m.closing, u.speed[0], u.speed_step)

    def field(self, name: str, i: int, t: float) -> str:
        if name == "speed":
            return whole(self.speed[i].at(t))
        if name == "height":
            return whole(self.height[i].at(t))
        if name == "g":
            return decimal(self.g[i].at(t))
        if name == "off_angle":
            return whole(self.off[i].at(t))
        raise KeyError(name)

    def unit(self, name: str) -> str:
        g, angle = ("g", looks.ANGLE_WORD.capitalize()) if self.mixed else ("G", looks.ANGLE_WORD)
        return {"speed": self.u.speed[1], "height": self.u.height[1], "g": g,
                "off_angle": "° " + angle}[name]  # fmt: skip

    def template(self, name: str) -> str:
        """Widest text the field shows anywhere in the flight (rendering is
        offline, so it is known), so a block keeps its width as values change
        and its digits stay in their columns."""
        held = {"speed": self.speed, "height": self.height, "g": self.g, "off_angle": self.off}
        return _widest([h.shown for h in held[name]], 1 if name == "g" else 0)

    def score_template(self) -> str:
        """Widest scoring time shown anywhere in the flight (it keeps
        counting after a win), as zeros with one decimal."""
        m = self.m
        if m.pair is None:
            return "0.0"
        big = max(float(np.nanmax(m.score[i])) if len(m.score[i]) else 0.0 for i in m.pair)
        return "0" * max(1, len(f"{int(big):d}")) + ".0"

    def range_template(self) -> str:
        return _widest([self.range.shown], 0)

    def closing_template(self) -> str:
        return "+" + _widest([np.abs(self.closing.shown)], 0)

    def range_text(self, t: float) -> str:
        return whole(self.range.at(t))

    def closing_text(self, t: float) -> str:
        return signed(self.closing.at(t))

    def state(self, i: int, t: float) -> CraftState | None:
        m = self.m
        o = m.opponent(i)
        if o is None:
            return None
        return craft_state(
            m.flag(m.scoring[i], t), m.won(i, t), m.flag(m.scoring[o], t), m.won(o, t),
            counter(m.at(m.score[i], t)), counter(m.at(m.score[o], t)),
        )  # fmt: skip

    def states(self, t: float) -> list[CraftState | None]:
        return [self.state(i, t) for i in range(len(self.m.crafts))]


def _widest(series: list[np.ndarray], digits: int) -> str:
    """A text as wide as the widest of these values when shown: zeros, a
    minus sign if any shows one (the lowest does if any does; a small
    negative that rounds to zero shows none)."""
    values = np.concatenate([np.asarray(v, float).ravel() for v in series])
    values = values[np.isfinite(values)]
    big = float(np.abs(values).max()) if len(values) else 0.0
    whole_digits = max(1, len(f"{round(big):d}"))
    text = "0" * whole_digits + ("." + "0" * digits if digits else "")
    if len(values):
        low = float(values.min())
        if (whole(low) if digits == 0 else decimal(low, digits)).startswith(MINUS):
            text = MINUS + text
    return text


def scorers(states: list[CraftState | None]) -> list[int]:
    """Aircraft that have the opponent in their zone now (a marker goes
    round the opponent)."""
    return [i for i, s in enumerate(states) if s is not None and s.in_zone]


def series_has(values: np.ndarray) -> bool:
    return bool(np.isfinite(values).any())
