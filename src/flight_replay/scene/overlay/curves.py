"""Two named values of one aircraft and their curves, on one plate along the bottom.

``[overlay.curves]`` puts any two channels of the file beside each other: what
happened and what an instrument, an estimate or a command said of it. The
values stand at the left; at the right both curves grow with the flight over a
time axis that does not move. Nothing later than the frame's time is drawn,
neither a curve nor a mark, so a clip does not tell its end at the start.

Values change on the ticks of the overlay's other readouts (``hold.py``); the
curves follow the channels themselves. Positions are in reference pixels (a
frame 1080 lines high), as everywhere in the overlay.
"""

from __future__ import annotations

import math

import numpy as np

from flight_replay.hud.draw import Pen, Rect
from flight_replay.hud.typeset import Face
from flight_replay.scene.overlay.config import CurvesOptions
from flight_replay.scene.overlay.elements import _finite_runs, rgba, scale_rect
from flight_replay.scene.overlay.hold import Held
from flight_replay.scene.overlay.look import CurvesLook
from flight_replay.scene.overlay.state import WHITE, _widest, decimal, whole


def ticks(low: float, high: float, most: int) -> np.ndarray:
    """At most ``most`` round numbers from ``low`` to ``high``, evenly apart (1, 2 or 5)."""
    raw = (high - low) / max(1, most - 1)
    ten = 10.0 ** math.floor(math.log10(raw))
    for step in (ten, 2 * ten, 5 * ten, 10 * ten, 20 * ten):
        first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
        if last - first + 1 <= most:
            return np.arange(first, last + 1) * step
    return np.array([low])


def tick_text(v: float) -> str:
    return whole(v) if abs(v - round(v)) < 1e-9 else decimal(v, 2).rstrip("0")


def spread(centers: list[float], widths: list[float], span: tuple[float, float],
           gap: float) -> list[float]:  # fmt: skip
    """Left edges of texts wanted centred at ``centers`` (rising), moved as
    little as needed so that none covers the one before and all stay in
    ``span``; of two that are close, one moves left and one right."""
    left = [c - w / 2 for c, w in zip(centers, widths, strict=True)]
    for _ in range(50):
        moved = False
        for k in range(len(left)):
            low = min(max(left[k], span[0]), max(span[0], span[1] - widths[k]))
            moved |= abs(low - left[k]) > 0.01
            left[k] = low
        for k in range(len(left) - 1):
            over = left[k] + widths[k] + gap - left[k + 1]
            if over > 0.01:
                left[k] -= over / 2
                left[k + 1] += over / 2
                moved = True
        if not moved:
            break
    return left


class Curves:
    """The plate of ``[overlay.curves]``."""

    def __init__(self, cfg: CurvesOptions, look: CurvesLook, flight, duration: float,
                 rate: float, tempo) -> None:  # fmt: skip
        self.cfg, self.look, self.flight, self.tempo = cfg, look, flight, tempo
        for name in cfg.channels:
            if not flight.has(name):
                have = ", ".join(sorted(flight.channels()))
                raise ValueError(
                    f"[overlay.curves] channels: no channel {name!r}; the file has {have}"
                )
            if flight[name].v.ndim != 1:
                raise ValueError(f"[overlay.curves] channels: {name!r} is not a single number")
        self.start = 0.0 if cfg.start is None else cfg.start
        self.end = duration if cfg.end is None else min(cfg.end, duration)
        if self.end <= self.start:
            raise ValueError("[overlay.curves] end must be after start, inside the flight")
        self.zero = self.start if cfg.zero is None else cfg.zero

        def held(k, scale):
            pace = tempo.pace(duration, "right")
            step = 10.0**-cfg.decimals
            return Held(lambda p: self.values(k, tempo.flight(p)) * scale, pace, step,
                        rate=rate / tempo.speed)  # fmt: skip

        both = range(2)
        self.first = [held(k, 1.0) for k in both]
        self.second = [held(k, cfg.second_scale) for k in both] if cfg.second_unit else None
        shown = np.linspace(self.start, self.end, 2000)
        seen = np.concatenate([self.values(k, shown) for k in both])
        seen = seen[np.isfinite(seen)]
        low, high = (float(seen.min()), float(seen.max())) if len(seen) else (0.0, 1.0)
        room = 0.05 * (high - low) or 1.0
        self.low = low - room if cfg.low is None else cfg.low
        self.high = high + room if cfg.high is None else cfg.high
        if self.high <= self.low:
            raise ValueError("[overlay.curves] high must be above low")
        lk = look
        self.name_face, self.value_face = Face(lk.font, lk.name_cap), Face(lk.bold, lk.value_cap)
        self.unit_face, self.axis_face = Face(lk.font, lk.unit_cap), Face(lk.font, lk.axis_cap)
        # every column as wide as the widest text of the flight: nothing moves as values change
        widest = _widest([h.shown for h in self.first], cfg.decimals)
        self.value_w = max(self.value_face.width(widest), self.value_face.width("--"))
        width = self.value_w + lk.gap + self.unit_face.width(cfg.unit)
        self.second_x = width + 2 * lk.gap
        if self.second:
            widest = _widest([h.shown for h in self.second], cfg.decimals)
            width = self.second_x + self.unit_face.width(f"{widest} {cfg.second_unit}")
        self.left_w = max([width] + [self.name_face.width(n) for n in cfg.shown_names()])
        self.y_ticks = ticks(self.low, self.high, 4)
        self.x_ticks = ticks(self.start - self.zero, self.end - self.zero, 8)
        self.tick_w = max([self.axis_face.width(tick_text(v)) for v in self.y_ticks]
                          + [self.axis_face.width(cfg.unit)])  # fmt: skip
        self.marks = sorted((m for m in cfg.marks if self.start <= m.at <= self.end),
                            key=lambda m: m.at)  # fmt: skip

    def values(self, k: int, times) -> np.ndarray:
        """Channel ``k`` at flight ``times`` in the shown unit, NaN where it has
        no value: outside its data and, with ``gap``, between two samples
        further apart than that."""
        name = self.cfg.channels[k]
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        v = np.asarray(self.flight.sample_many(times, [name])[name], dtype=np.float64)
        if self.cfg.gap is not None:
            t = self.flight[name].t
            after = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
            hole = (t[after] - t[after - 1] > self.cfg.gap) & (times < t[after])
            v = np.where(hole & (times > t[after - 1]), np.nan, v)
        return v * self.cfg.scale

    def describe(self) -> str:
        """What the plate shows, for ``scene check``."""
        cfg = self.cfg
        unit = f" {cfg.unit}" if cfg.unit else ""
        return (
            f"{cfg.channels[0]} and {cfg.channels[1]}, {self.low:g} to {self.high:g}{unit}, "
            f"flight {self.start:g} to {self.end:g} s, {len(self.marks)} of {len(cfg.marks)} marks"
        )

    def box(self, safe: Rect) -> Rect:
        return (safe[0], safe[3] - self.cfg.height, safe[2], safe[3])

    def plot(self, safe: Rect) -> Rect:
        """The area of the curves inside the plate."""
        lk = self.look
        x0, y0, x1, y1 = self.box(safe)
        left = x0 + 3 * lk.pad + self.left_w + self.tick_w + lk.gap
        top = y0 + lk.pad + lk.axis_cap + lk.gap
        return (left, top, x1 - lk.pad, y1 - lk.pad - lk.axis_cap - lk.gap)

    def fits(self, safe: Rect) -> bool:
        x0, y0, x1, y1 = self.plot(safe)
        return x1 - x0 >= self.look.least[0] and y1 - y0 >= self.look.least[1]

    def draw(self, pen: Pen, u: float, safe: Rect, pace: float) -> None:
        lk, cfg = self.look, self.cfg
        t = float(self.tempo.flight(pace))
        name, value, unit, axis = (f.with_cap(f.cap * u) for f in (
            self.name_face, self.value_face, self.unit_face, self.axis_face))  # fmt: skip
        colors = [rgba(c) for c in cfg.colors]
        x0, y0, _, y1 = self.box(safe)
        pen.plate(scale_rect(self.box(safe), u), lk.plate, lk.glass, u)

        def write(x, y, text, face, color, align="left"):
            pen.write(x * u, y * u, text, face, color, align, outline=0.0)

        # the values at the left, one under the other
        tall = lk.name_cap + lk.gap + lk.value_cap
        for k in range(2):
            top = y0 + (y1 - y0) * (1 + 2 * k) / 4 - tall / 2 + (0.5 - k) * lk.pad / 2
            x = x0 + lk.pad
            write(x, top + lk.name_cap, cfg.shown_names()[k], name, lk.dim)
            base = top + tall
            write(x, base, self._text(self.first[k], pace), value, colors[k])
            write(x + self.value_w + lk.gap, base, cfg.unit, unit, lk.dim)
            if self.second:
                text = f"{self._text(self.second[k], pace)} {cfg.second_unit}"
                write(x + self.second_x, base, text, unit, lk.dim)
        # the axes
        px0, py0, px1, py1 = self.plot(safe)
        rule = px0 - self.tick_w - lk.gap - lk.pad
        pen.line((rule * u, (y0 + lk.pad) * u), (rule * u, (y1 - lk.pad) * u), lk.grid, 1.5 * u,
                 outline=0.0)  # fmt: skip

        def at_x(s):
            return px0 + (np.asarray(s) - self.start) / (self.end - self.start) * (px1 - px0)

        def at_y(v):
            v = np.clip(v, self.low, self.high)
            return py1 - (v - self.low) / (self.high - self.low) * (py1 - py0)

        for v in self.y_ticks:
            y = float(at_y(v))
            pen.line((px0 * u, y * u), (px1 * u, y * u), lk.grid, 1.2 * u, outline=0.0)
            write(px0 - lk.gap, y + lk.axis_cap / 2, tick_text(v), axis, lk.dim, "right")
        head = y0 + lk.pad + lk.axis_cap  # baseline of the unit and of the marks' words
        if cfg.unit:
            write(px0 - lk.gap, head, cfg.unit, axis, lk.dim, "right")
        for s in self.x_ticks:
            write(float(at_x(s + self.zero)), y1 - lk.pad, f"{tick_text(s)} s", axis, lk.dim,
                  "center")  # fmt: skip
        # the marks, from their time on
        places = spread([float(at_x(m.at)) for m in self.marks],
                        [self.axis_face.width(m.text) for m in self.marks],
                        (px0, px1), 2 * lk.gap)  # fmt: skip
        pen.flush()
        for m, x in zip(self.marks, places, strict=True):
            if m.at > t:
                continue
            since = pace - self.tempo.pace(m.at)
            with pen.opacity(0.3 + 0.7 * since / lk.fade if since < lk.fade else 1.0):
                mx = float(at_x(m.at))
                pen.line((mx * u, py1 * u), (mx * u, (py0 - lk.gap / 3) * u), lk.mark, 2.0 * u,
                         (7 * u, 6 * u), outline=0.0, cap="butt")  # fmt: skip
                write(x, head, m.text, axis, WHITE)
                pen.flush()
        # the curves, up to now
        now = min(t, self.end)
        if now < self.start:
            return
        grid = np.linspace(self.start, self.end, max(2, round(px1 - px0)))
        times = np.append(grid[grid < now], now)
        for k, color in enumerate(colors):
            pts = np.stack([at_x(times), at_y(self.values(k, times))], axis=-1) * u
            for run in _finite_runs(pts):
                pen.polyline(run, color, lk.line * u, outline=0.0)
            if t <= self.end and np.isfinite(pts[-1]).all():
                pen.dot(tuple(pts[-1]), lk.dot * u, color)
        pen.flush()

    def _text(self, held: Held, pace: float) -> str:
        v = held.at(pace)
        return whole(v) if self.cfg.decimals == 0 else decimal(v, self.cfg.decimals)
