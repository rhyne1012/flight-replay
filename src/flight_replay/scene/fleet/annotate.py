"""The 2D layer of a fleet scene: title, clock, legend, counters, labels.

The look is the pursuit overlay's (scene/overlay): title and clock without a
plate on a soft dark shadow (``TitleBlock`` and ``Clock`` are reused as
they are), data in B612 on the overlay's glass (``[annotations] plate``):
counters and the lane strip as capsules with thin rules for bars, the
legend on a rounded plate, a label as a small capsule stained with its
flight's colour; ``plate = "flat"`` keeps the square near-black plates with
thick bars. Sizes are reference pixels of a frame 1080 lines high. Everything is drawn through
``hud/draw.py``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import skia

from flight_replay.hud.draw import Pen
from flight_replay.hud.style import Style, StyleConfig
from flight_replay.hud.typeset import Face
from flight_replay.scene.fleet.style import Legend, colormap, hex_rgb, ordered
from flight_replay.scene.overlay.elements import Clock, TitleBlock, rgba
from flight_replay.scene.overlay.look import (
    CLEAR_GLASS,
    CLEAR_TEXT_SHADOW,
    DIM,
    GLASS,
    PLATE,
    SHADOW,
    clock_look,
    title_look,
)

REFERENCE_HEIGHT = 1080.0
WHITE = (255, 255, 255, 255)
BAR_BACK = (255, 255, 255, 60)
DATA_FONT, DATA_BOLD = "B612-Regular.ttf", "B612-Bold.ttf"
PAD = 14.0  # inside a plate, ref px
GAP = 16.0  # between blocks, ref px
COUNTER_W = 300.0
LANE_STRIP_H = 74.0
LABEL_LEADER = 18.0
RULE_H = 4.0  # a bar on glass: a thin rule, as the tag's
CAPSULE_PAD = 26.0  # text from a capsule's end
LEGEND_RADIUS = 18.0
STAIN, STAIN_ALPHA = 70.0, 170  # a label's colour at its end, as the pursuit tag's


class SignedClock(Clock):
    """The game's clock, also for times before zero (-mm:ss.s)."""

    def text(self, t: float) -> str:
        sign = "-" if t < -1e-9 else ""
        step = 10.0**-self.decimals
        a = np.floor(abs(t) / step + 1e-6) * step
        minutes, seconds = divmod(a, 60.0)
        width = 3 + self.decimals if self.decimals else 2
        return f"{sign}{int(minutes):02d}:{seconds:0{width}.{self.decimals}f}"


@dataclass
class PanelState:
    """What the layer needs of one panel at one time."""

    rect: tuple[float, float, float, float]  # pixels in the frame
    caption: str
    panel: object  # config.FleetPanel
    view: object  # camera View
    opacity: np.ndarray  # (N,)
    positions: np.ndarray  # (N, 3) NED, as drawn


def counted(panel, counter, t: float, opacity=None) -> tuple[np.ndarray, np.ndarray]:
    """Which flights meet a counter's condition at ``t`` (N,) bool, and
    which are counted at all: those of the groups drawn, and with ``among
    = "shown"`` only those drawn at ``t`` (``opacity``: the frame's, (N,))."""
    tracks, style = panel.tracks, panel.style
    if counter.channel not in tracks.channels:
        raise ValueError(
            f"annotations.counter: no channel {counter.channel!r} "
            f"({', '.join(tracks.channels) or 'none'})"
        )
    v = tracks.channel(counter.channel, np.array([t]))[:, 0]
    with np.errstate(invalid="ignore"):
        ok = v <= counter.below if counter.below is not None else v >= counter.above
    ok = np.where(np.isfinite(v), ok, False)
    member = np.ones(tracks.count, dtype=bool)
    groups = panel.config.fleet.show.groups
    if groups is not None:
        member = np.isin(style.groups, list(groups))
    if counter.among == "shown":
        from flight_replay.scene.fleet.renderer import is_drawn

        member &= is_drawn(style.opacity(t) if opacity is None else opacity)
    return ok & member, member


def _lane_values(panel, field: str) -> tuple[list[str], np.ndarray]:
    tracks = panel.tracks
    lay = panel.config.tracks.layout
    v = tracks.meta[field]
    text = np.array([str(x) if v.dtype == object else f"{x:g}" for x in v], dtype=object)
    if lay.mode == "lanes" and lay.lane_by == field and lay.lanes is not None:
        order = [str(x) if v.dtype == object else f"{float(x):g}" for x in lay.lanes]
    elif v.dtype == object:
        order = ordered(text)
    else:
        order = [f"{x:g}" for x in sorted(set(v.tolist()))]
    return order, text


class Annotator:
    """Draws ``[annotations]`` over a composed frame of ``size`` pixels.

    ``legends`` is one legend for the whole frame, or one per panel (when
    the panels' colours mean different things), each drawn in its panel.
    """

    def __init__(self, cfg, size: tuple[int, int], legends: list[Legend] | None) -> None:
        self.cfg = cfg
        self.size = size
        w, h = size
        self.u = h / REFERENCE_HEIGHT
        m = cfg.safe_area
        self.safe = (w * m / self.u, h * m / self.u, w * (1 - m) / self.u, h * (1 - m) / self.u)
        self.style = Style.resolve(StyleConfig(outline_alpha=200), h)
        self.legends = list(legends or [])
        t = cfg.title
        self.glass = {"glass": GLASS, "clear": CLEAR_GLASS}.get(cfg.plate)
        self.title = TitleBlock(title_look(t.style, t.font, t.second_font()), t.text,
                                t.subtitle, t.cap, t.subtitle_cap)  # fmt: skip
        self.line_face = Face(t.second_font() if t.style == "shadow" else DATA_FONT, t.line_cap)
        c = cfg.clock
        self.clock = SignedClock(clock_look(c.style, t.font), c.cap, c.decimals)
        self.value = Face(DATA_BOLD, 24.0, tabular=True)
        self.small = Face(DATA_FONT, 17.0)
        self.tiny = Face(DATA_FONT, 14.0, tabular=True)
        x0, y0, _, _ = self.safe
        bottom = y0
        if not self.title.empty:
            bottom = self.title.box(x0, y0)[3]
        bottom += len(t.lines) * t.line_cap * 1.9
        if c.show:
            bottom = max(bottom, y0 + self.clock.face.cap)
        self.header_bottom = bottom + GAP
        self._static = None  # the parts drawn once: (surface, image)

    # --- pieces ---------------------------------------------------------------------

    def _plate(self, pen: Pen, box, radius: float | None = None) -> float:
        """The plate under a block, ``box`` in ref px: flat, or glass with
        corners of ``radius`` ref px (default: a capsule). Returns the radius
        drawn, in pixels (0 for the flat plate)."""
        u = self.u
        rect = tuple(v * u for v in box)
        if self.glass is None:
            pen.plate(rect, PLATE)
            return 0.0
        r = (box[3] - box[1]) / 2 if radius is None else radius
        pen.plate(rect, PLATE, dataclasses.replace(self.glass, radius=r), u)
        return r * u

    def _bar(self, pen: Pen, x0: float, x1: float, y: float, share: float, color: str,
             thick: float = 10.0) -> None:  # fmt: skip
        """A bar from ``x0`` to ``x1`` (ref px) filled to ``share``: a bar
        ``thick`` high on a flat plate, a thin rule in its middle on glass."""
        u = self.u
        h = thick if self.glass is None else RULE_H
        y += (thick - h) / 2
        pen.fill_rect((x0 * u, y * u, x1 * u, (y + h) * u), BAR_BACK)
        if share > 0:
            pen.fill_rect((x0 * u, y * u, (x0 + (x1 - x0) * share) * u, (y + h) * u), rgba(color))

    def _title(self, pen: Pen) -> None:
        u = self.u
        x0, y0, _, _ = self.safe
        if not self.title.empty:
            self.title.draw(pen, u, x0, y0)
            y = self.title.box(x0, y0)[3]
        else:
            y = y0
        lk = self.title.look
        shadow = None
        if lk.shadow is not None:
            from flight_replay.hud.draw import Shadow

            shadow = Shadow(SHADOW.color, SHADOW.sigma * u)
        face = self.line_face.with_cap(self.line_face.cap * u)
        for line in self.cfg.title.lines:
            y += self.line_face.cap * 1.9
            if lk.plate is not None:
                wdt = self.line_face.width(line)
                pen.plate(((x0 - 6) * u, (y - self.line_face.cap - 6) * u, (x0 + wdt + 6) * u,
                           (y + 6) * u), PLATE)  # fmt: skip
            pen.write(x0 * u, y * u, line, face, lk.sub_color, outline=0.0, shadow=shadow)

    def _clock(self, pen: Pen, t: float) -> None:
        _, y0, x1, _ = self.safe
        self.clock.draw(pen, self.u, x1, y0, t)

    def _caption(self, pen: Pen, st: PanelState, cap: float) -> float:
        """Caption centred at the top of a panel; returns the y below it (ref px)."""
        u = self.u
        y = self.header_bottom
        if not st.caption:
            return y
        face = Face(self.cfg.title.font, cap)
        x = (st.rect[0] + st.rect[2]) / 2 / u
        from flight_replay.hud.draw import Shadow

        pen.write(x * u, (y + cap) * u, st.caption, face.with_cap(cap * u), WHITE, "center",
                  outline=0.0, shadow=Shadow(SHADOW.color, SHADOW.sigma * u))  # fmt: skip
        return y + cap + GAP

    def _counter(self, pen: Pen, x1: float, y: float, label: str, n: int, total: int,
                 color: str) -> float:  # fmt: skip
        """A counter plate with its right edge at ``x1``, top at ``y`` (ref
        px); returns its bottom."""
        u = self.u
        w = COUNTER_W if self.glass is None else COUNTER_W + 2 * (CAPSULE_PAD - PAD)
        h = PAD + self.value.cap + 12 + 10 + PAD
        x0 = x1 - w
        self._plate(pen, (x0, y, x1, y + h))
        pad = PAD if self.glass is None else CAPSULE_PAD
        bl = y + PAD + self.value.cap
        pen.write((x0 + pad) * u, bl * u, label, self.small.with_cap(self.small.cap * u), DIM,
                  outline=0.0)  # fmt: skip
        txt = f"{n} / {total}"
        pen.write((x1 - pad) * u, bl * u, txt, self.value.with_cap(self.value.cap * u), WHITE,
                  "right", outline=0.0)  # fmt: skip
        self._bar(pen, x0 + pad, x1 - pad, bl + 12, n / total if total else 0.0, color)
        return y + h

    def _lane_strip(self, pen: Pen, st: PanelState, counter, t: float, bottom: float) -> float:
        """One bar per value of ``counter.by`` along the panel's bottom; returns its top."""
        u = self.u
        ok, member = counted(st.panel, counter, t, st.opacity)
        order, values = _lane_values(st.panel, counter.by)
        x0 = st.rect[0] / u + self.safe[0] * (1 if st.rect[0] == 0 else 0.4)
        x1 = st.rect[2] / u - self.safe[0] * (1 if st.rect[2] >= self.size[0] - 1 else 0.4)
        top = bottom - LANE_STRIP_H
        self._plate(pen, (x0, top, x1, bottom))
        inset = 0.0 if self.glass is None else 14.0  # the capsule's ends
        x0, x1 = x0 + inset, x1 - inset
        cw = (x1 - x0) / max(len(order), 1)
        head = Face(DATA_BOLD, 17.0)
        for j, name in enumerate(order):
            m = member & (values == name)
            n, total = int((ok & m).sum()), int(m.sum())
            cx = x0 + (j + 0.5) * cw
            shown = counter.names.get(name, name)
            pen.write(cx * u, (top + 8 + head.cap) * u, shown, head.with_cap(head.cap * u), WHITE,
                      "center", outline=0.0)  # fmt: skip
            bx0, bx1 = x0 + j * cw + 8, x0 + (j + 1) * cw - 8
            by = top + 34
            self._bar(pen, bx0, bx1, by, n / total if total else 0.0, counter.color, 9.0)
            pen.write(
                cx * u,
                (by + 15 + self.tiny.cap) * u,
                f"{n} / {total}",
                self.tiny.with_cap(self.tiny.cap * u),
                DIM,
                "center",
                outline=0.0,
            )
        return top

    def _legend(self, pen: Pen, lg: Legend, x0: float, bottom: float,
                right: float | None = None) -> None:  # fmt: skip
        if lg is None or lg.kind == "none":
            return
        u = self.u
        names = self.cfg.legend.names
        title = self.cfg.legend.title or lg.title
        head = Face(DATA_BOLD, 17.0)
        rows = []
        if lg.kind == "groups":
            rows = [(names.get(g, g), c) for g, c in lg.items]
            w = (
                max([self.small.width(r[0]) for r in rows] + [head.width(title) - 26])
                + 26
                + 2 * PAD
            )
            h = PAD + (head.cap + 12 if title else 0) + len(rows) * (self.small.cap + 12) - 12 + PAD
        else:
            ends = self._ends(lg)
            w = max(260.0, sum(self.tiny.width(e) for e in ends) + 24 + 2 * PAD)
            h = PAD + (head.cap + 12 if title else 0) + 12 + 10 + self.tiny.cap + PAD
        if right is not None:
            x0 = right - w
        top = bottom - h
        self._plate(pen, (x0, top, x0 + w, bottom), LEGEND_RADIUS)
        y = top + PAD
        if title:
            pen.write((x0 + PAD) * u, (y + head.cap) * u, title, head.with_cap(head.cap * u), WHITE,
                      outline=0.0)  # fmt: skip
            y += head.cap + 12
        if lg.kind == "groups":
            for name, color in rows:
                sw = self.small.cap
                pen.fill_rect(((x0 + PAD) * u, y * u, (x0 + PAD + sw) * u, (y + sw) * u),
                              rgba(color))  # fmt: skip
                pen.write((x0 + PAD + sw + 10) * u, (y + sw) * u, name,
                          self.small.with_cap(self.small.cap * u), WHITE, outline=0.0)  # fmt: skip
                y += self.small.cap + 12
            return
        bx0, bx1 = x0 + PAD, x0 + w - PAD
        steps = 48
        cols = colormap(lg.stops, (np.arange(steps) + 0.5) / steps)
        for k in range(steps):
            a = bx0 + (bx1 - bx0) * k / steps
            b = bx0 + (bx1 - bx0) * (k + 1) / steps + 0.5
            c = (*tuple(round(v * 255) for v in cols[k]), 255)
            pen.fill_rect((a * u, y * u, b * u, (y + 10) * u), c)
        y += 10 + 8 + self.tiny.cap
        tf = self.tiny.with_cap(self.tiny.cap * u)
        low, high = self._ends(lg)
        pen.write(bx0 * u, y * u, low, tf, DIM, outline=0.0)
        pen.write(bx1 * u, y * u, high, tf, DIM, "right", outline=0.0)

    def _ends(self, lg: Legend) -> tuple[str, str]:
        """The texts under a colour scale's ends: the value, and the word for
        that end ([annotations.legend] low, high) when one is given."""
        lo, hi = self.cfg.legend.low, self.cfg.legend.high
        return (f"{lg.low:g} {lo}" if lo else f"{lg.low:g}",
                f"{hi} {lg.high:g}" if hi else f"{lg.high:g}")  # fmt: skip

    def _labels(self, pen: Pen, st: PanelState, t: float) -> None:
        style, tracks = st.panel.style, st.panel.tracks
        if not style.highlight.any() or st.view is None:
            return
        u = self.u
        w = st.rect[2] - st.rect[0]
        h = st.rect[3] - st.rect[1]
        field = st.panel.config.annotations.labels.text
        face = self.small.with_cap(self.small.cap * u)
        with pen.clip(tuple(float(v) for v in st.rect)):  # a label stays in its panel
            for i in np.flatnonzero(style.highlight):
                if st.opacity[i] <= 0 or not np.isfinite(st.positions[i]).all():
                    continue
                xy, z = st.view.project(st.positions[i][None], w / h)
                if not (z[0] > 0.5 and abs(xy[0, 0]) < 1.1 and abs(xy[0, 1]) < 1.1):
                    continue
                px = st.rect[0] + (xy[0, 0] + 1) / 2 * w
                py = st.rect[1] + (1 - xy[0, 1]) / 2 * h
                text = tracks.ids[i]
                if field in tracks.meta and str(tracks.meta[field][i]):
                    v = tracks.meta[field][i]
                    text = str(v) if tracks.meta[field].dtype == object else f"{v:g}"
                tw = self.small.width(text)
                lx, ly = px + LABEL_LEADER * u, py - LABEL_LEADER * u
                color = (*tuple(round(c * 255) for c in style.colors(t)[i]), 255)
                if self.glass is None:
                    pen.line((px + 4 * u, py - 4 * u), (lx, ly), WHITE, 1.5 * u, outline=1.4 * u)
                if self.glass is None:
                    box = (lx, ly - (self.small.cap + 2 * 8) * u, lx + (tw + 2 * 8 + 6) * u, ly)
                    pen.plate(box, PLATE)
                    pen.fill_rect((box[0], box[1], box[0] + 6 * u, box[3]), color)
                    pen.write(box[0] + (6 + 8) * u, ly - 8 * u, text, face, WHITE, outline=0.0)
                    continue
                # On glass: a capsule stained with the flight's colour at the
                # end by the aircraft, no leader (as the pursuit tag).
                hh = self.small.cap + 2 * 9
                box = (px + 14 * u, py - (14 + hh) * u, px + (14 + tw + 2 * 16) * u, py - 14 * u)
                r = self._plate(pen, tuple(v / u for v in box))
                pen.wash((box[0], box[1], box[0] + STAIN * u, box[3]), (*color[:3], STAIN_ALPHA),
                         box, r, "right")  # fmt: skip
                pen.write(box[0] + 16 * u, box[3] - 9 * u, text, face, WHITE, outline=0.0)
                pen.flush()  # each label whole: one's glass under its own text only

    # --- the whole layer ---------------------------------------------------------

    def draw(self, frame: np.ndarray, t: float, shown_t: float, states: list[PanelState],
             caption_cap: float) -> np.ndarray:  # fmt: skip
        """Draw over ``frame`` (H, W, 4) uint8 at scene time ``t``; the clock
        shows ``shown_t``."""
        if not frame.flags.writeable or not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame).copy()
        if self._static is None:
            layer = np.zeros_like(frame)
            surface = skia.Surface(layer)
            self._pass(Pen(surface.getCanvas(), self.style), t, shown_t, states, caption_cap,
                       static=True)  # fmt: skip
            self._static = (surface, surface.makeImageSnapshot())
        surface = skia.Surface(frame)
        canvas = surface.getCanvas()
        canvas.drawImage(self._static[1], 0, 0)
        self._pass(Pen(canvas, self.style), t, shown_t, states, caption_cap, static=False)
        return frame

    def _pass(self, pen: Pen, t: float, shown_t: float, states: list[PanelState],
              caption_cap: float, static: bool) -> None:  # fmt: skip
        """The parts that never change (title, captions, legend: drawn once)
        or those that do (clock, counters, labels)."""
        cfg = self.cfg
        u = self.u
        x0, _, x1, y1 = self.safe
        legend_done = False
        # Glass blurs the picture under it, so a legend on glass is drawn on
        # every frame; on a flat plate it is drawn once with the title.
        legend_now = static == (self.glass is None)
        if self.glass is not None and self.cfg.plate == "clear":
            pen.plain_shadow = CLEAR_TEXT_SHADOW
        for k, st in enumerate(states):
            if static:
                below = self._caption(pen, st, caption_cap)
            else:
                below = self.header_bottom + (caption_cap + GAP if st.caption else 0.0)
            right = st.rect[2] / u - (self.safe[0] if k == len(states) - 1 else 12.0)
            y = below if len(states) > 1 or st.caption else self.header_bottom
            bottom = y1
            for c in st.panel.config.annotations.counter:
                if c.of == "group":
                    if static:
                        bottom -= LANE_STRIP_H + GAP
                    else:
                        bottom = self._lane_strip(pen, st, c, t, bottom) - GAP
                    continue
                if static:
                    y += PAD + self.value.cap + 22 + PAD + 10
                    continue
                ok, member = counted(st.panel, c, t, st.opacity)
                y = self._counter(pen, right, y, c.label, int(ok.sum()), int(member.sum()),
                                  c.color) + 10  # fmt: skip
            if st.panel.config.annotations.labels.show and not static:
                self._labels(pen, st, t)
            own = len(self.legends) == len(states) > 1  # one legend per panel
            if cfg.legend.show and legend_now and not legend_done and self.legends:
                lg = self.legends[k if own else 0]
                pos = cfg.legend.position
                last = k == len(states) - 1
                if pos == "bottom-left" and (own or k == 0):
                    self._legend(pen, lg, max(x0, st.rect[0] / u + x0 * 0.4), bottom)
                    legend_done = not own
                elif pos == "bottom-right" and (own or last):
                    self._legend(pen, lg, 0.0, bottom, right=right if own else x1)
                    legend_done = not own
                elif pos == "top-right" and (own or last):
                    edge = right if own else x1
                    self._legend(pen, lg, 0.0, y + 4 + self._legend_height(lg), right=edge)
                    legend_done = not own
            pen.flush()
        if static:
            self._title(pen)
        elif cfg.clock.show:
            self._clock(pen, shown_t)
        pen.flush()

    def _legend_height(self, lg: Legend) -> float:
        if lg is None or lg.kind == "none":
            return 0.0
        head = 17.0 + 12 if (self.cfg.legend.title or lg.title) else 0.0
        if lg.kind == "groups":
            return PAD + head + len(lg.items) * (self.small.cap + 12) - 12 + PAD
        return PAD + head + 12 + 10 + self.tiny.cap + PAD


def hex_to_rgba(code: str) -> tuple[int, int, int, int]:
    r, g, b = (round(c * 255) for c in hex_rgb(code))
    return (r, g, b, 255)
