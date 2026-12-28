"""The overlay over one rendered frame: measurement, plan and drawing together.

``Overlay`` is built once per scene: it measures the whole flight, holds the
readouts and plans the labels over the whole file (not only the clip), so
every frame depends on its time alone and ``scene frame --at T`` equals the
clip's frame at T. ``draw(frame, p, coverage)`` then draws over a rendered
RGBA frame in place.

Frames are addressed by pace (``scene/tempo.py``: video time in flight
seconds at the normal rate), which is the flight time unless the scene has
slow motion or holds. What shows the flight (positions, scoring states,
trails, the clock) is taken at the frame's flight time; what animates for
the viewer (label and readout moves, digit changes, the tempo cue) runs on
pace, so it keeps its pace in slow motion and through a hold. The order:

1. under the aircraft (a layer cut by the aircraft coverage and by the
   plates): the 2D trails;
2. the line of sight and the marker; the readout;
3. each label (plate, identity bar, leader, rows);
4. title and clock.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import skia

from flight_replay.hud.draw import Layer, Pen, Rect
from flight_replay.hud.style import Style, StyleConfig
from flight_replay.scene.overlay import look as looks
from flight_replay.scene.overlay.config import OverlayConfig
from flight_replay.scene.overlay.curves import Curves
from flight_replay.scene.overlay.elements import (
    BlockLabel,
    ChipLabel,
    Clock,
    Content,
    Panel,
    Readout,
    Strip,
    TagLabel,
    TitleBlock,
    draw_dots_trail,
    draw_line_of_sight,
    draw_line_trail,
    draw_marker,
    draw_ribbon_trail,
    rgba,
    scale_rect,
)
from flight_replay.scene.overlay.look import (
    BARE_TAG,
    BLOCK_LOOKS,
    CHIP,
    CLEAR_GLASS,
    CLEAR_TEXT_SHADOW,
    CURVES,
    CURVES_CLEAR,
    GLASS,
    INSET,
    READOUT_LOOKS,
    SAFE_GAP,
    STRIP,
    TAG,
    clock_look,
    scaled_look,
    title_look,
)
from flight_replay.scene.overlay.measure import Craft, Measures
from flight_replay.scene.overlay.placement import (
    GLIDE_LINE_STEP,
    GLIDE_SMOOTH,
    SETTLE_GAP,
    Drawn,
    Geometry,
    OffsetGrid,
    Plan,
    _fall,
    _inside,
    clip_line,
    edge_anchor,
    free_steps,
    glide,
    glide_costs,
    label_box,
    leader,
    los_segment,
    own_square,
    plan,
    plan_times,
    reach,
    readout_box,
    settle,
    smooth_runs,
    unit_vector,
)
from flight_replay.scene.overlay.state import (
    WHITE,
    Readouts,
    lower_case,
    scorers,
    second_units,
    units,
)
from flight_replay.scene.overlay.tempo import TempoCue
from flight_replay.scene.scoring import ScoringTimeline, resolve_pair
from flight_replay.scene.screen import OnScreen, Projector

REFERENCE_HEIGHT = 1080.0
INSET_MIN = 160.0  # a cockpit picture narrower than this beside the bar goes above it
BLOCK_LEADERS = (70.0, 110.0, 150.0)  # block and outline labels: leader lengths tried, ref px
TRAIL_STEP_S = 0.1  # trail line sample spacing
AVOID_S = 2.0  # seconds of trail that labels keep off
CUT_TILE = 32  # px: the trails are cut by the aircraft and the plates tile by tile
DRAWN_STEP_S = 1 / 30  # video seconds between the steps of the drawn path (``Overlay.drawn``)
CUT_EPS = 1e-6  # pace seconds: the drawn path's last step before a cut is this much before it
ACCEL_S = 0.3  # video seconds a planned move takes to gather its full speed (and to lose it)


@dataclass(frozen=True)
class Prepared:
    """What the overlay draws at one time (``Overlay.prepare``)."""

    t: float  # flight time
    pace: float  # the frame's pace (scene/tempo.py): t unless the scene has tempo or holds
    labels: dict  # aircraft -> (box, leader start, leader end, bar on the left)
    rbox: tuple | None  # the readout's box
    seg: tuple | None  # the line of sight
    marks: list  # (OnScreen, how far its marker has closed in (0 to 1), colour) per mark
    readout: tuple[str, str] | None  # range and closing speed text
    contents: dict  # aircraft -> Content of its label
    trails: list  # Overlay._trail_marks
    alphas: dict | None = None  # block (aircraft, "readout") -> opacity below 1 (a cut's fade)


@dataclass(frozen=True)
class Member:
    """One aircraft as the overlay knows it."""

    key: str  # ACMI id
    callsign: str  # shown first in its label
    role: str  # shown after the callsign
    color: str  # identity colour "#rrggbb"
    trail_s: float  # seconds of trail
    name: str = ""  # the file's Name (the aircraft type), for role = "name"


def scaled(o: OnScreen, k: float) -> OnScreen:
    return OnScreen(o.key, o.xy * k, o.depth, o.points * k, o.radius * k)


def _on(xy: np.ndarray, points: np.ndarray) -> OnScreen:
    """An aircraft drawn at ``xy`` with silhouette ``points`` (NaN rows dropped)."""
    return OnScreen("", xy, 1.0, points[np.isfinite(points).all(axis=1)])


class Overlay:
    def __init__(
        self,
        config: OverlayConfig,
        members: list[Member],
        projector: Projector,
        flights: list,
        duration: float,
        cuts: list[float] = (),
        tempo=None,
        scoring: ScoringTimeline | None = None,
        frame_size: tuple[int, int] | None = None,
        layout=None,
    ) -> None:
        """``frame_size``: the frame's, when the outside view (``projector``'s
        size) fills only part of it (the left half of a split layout);
        ``layout``: which picture is large when (``scene/layout.py``; None:
        from ``[overlay.inset]`` alone)."""
        from flight_replay.scene.tempo import TimeMap

        self.config = config
        self.members = members
        self.projector = projector
        self.duration = float(duration)
        self.tempo = tempo if tempo is not None else TimeMap()
        # planning runs on pace: its span and the cuts (camera cuts at flight times) by pace
        self.pace_duration = self.tempo.pace(self.duration, "right")
        self.cuts = [self.tempo.pace(c, "left") for c in cuts if 0 < c < duration]
        w, h = projector.size if frame_size is None else frame_size
        self.size = (w, h)
        self.u = h / REFERENCE_HEIGHT
        m = config.placement.safe_area
        self.safe = (w * m / self.u, h * m / self.u, w * (1 - m) / self.u, h * (1 - m) / self.u)
        # the outside view: the whole frame, or its left half; the aircraft's
        # labels, leaders, trails and marks stay in it
        pw = projector.size[0]
        self.picture = (0.0, 0.0, pw / self.u, h / self.u)
        self.label_safe = (self.safe[0], self.safe[1], min(self.safe[2], (pw - w * m) / self.u),
                           self.safe[3])  # fmt: skip
        self.style = Style.resolve(StyleConfig(outline_alpha=200), h)
        crafts = [
            Craft(mb.key, fl, lambda times, i=i: projector.poses(i, times))
            for i, (mb, fl) in enumerate(zip(members, flights, strict=True))
        ]
        if scoring is None:  # alone (not from a scene): the rule of [overlay.scoring]
            sc = config.scoring
            try:
                pair = resolve_pair([mb.key for mb in members], config.pair)
            except ValueError as e:
                raise ValueError(f"overlay.{e} shown") from None
            self.measures = Measures(crafts, duration, pair, sc.rule(), sc.source,
                                     speed=config.label.speed)  # fmt: skip
        else:
            self.measures = Measures(crafts, duration, speed=config.label.speed, scoring=scoring)
        self.pair = self.measures.pair
        range_unit = config.range_unit
        if range_unit == "auto":
            range_unit = "m" if config.units == "metric" else "ft"
        self.units = units(config.units, range_unit, config.speed_unit)
        self.mixed = config.case == "mixed"
        if self.mixed:
            self.units = lower_case(self.units)
        self.readouts = Readouts(self.measures, self.units, config.digit_rate, self.tempo,
                                 self.mixed)  # fmt: skip
        self.strip, self.second = self._strip()
        self.curves = self._curves(flights)  # two values and their curves ([overlay.curves])
        self.insets = None  # the cockpit pictures over the strip's panels ([overlay.inset])
        ins = config.inset
        if ins.show and (self.strip is not None or ins.place == "corners"):
            from flight_replay.scene.overlay.inset import CockpitInsets, corner_panels

            look = self._plate(INSET)
            on_bar = self.strip is not None and self.strip.layout == "bar"
            if ins.place == "panels" and not on_bar:
                left, _, right = self.strip.boxes(self.safe)
                whose = tuple(self.pair)
            else:  # the bottom corners: the pair, or the scene's first two aircraft
                width = ins.width
                area = self.safe
                if on_bar:  # beside the bar, not over its ends
                    bar = self.strip.bar(self.safe)
                    room = bar[0] - SAFE_GAP - self.safe[0]
                    if room >= INSET_MIN:
                        width = min(width, room)
                    else:  # a narrow frame: no room beside the bar, so above it
                        area = (area[0], area[1], area[2], bar[1] - SAFE_GAP)
                        width = min(width, (area[2] - area[0] - SAFE_GAP) / 2)
                left, right = corner_panels(area, width, look.gap)
                whose = tuple(self.pair) if self.pair is not None else tuple(range(len(crafts)))[:2]
            self.insets = CockpitInsets(look, (left, right), whose,
                                        ins.aircraft, ins.symbols, ins.fov, ins.frame,
                                        ins.name)  # fmt: skip
            if not self.insets.boxes:
                self.insets = None
        from flight_replay.scene.layout import layout_of
        from flight_replay.scene.overlay.inset import Symbols

        if layout is None:
            layout = layout_of(ins, self.pair if self.insets is not None or ins.split else None)
        cockpit = ins.show and (ins.main == "cockpit" or layout.any_cockpit)
        if cockpit and self.insets is None and not ins.split:
            raise ValueError(
                "the cockpit as the large picture ([overlay.inset] main or a shot's main) needs "
                "the cockpit pictures: a pursuit game of two aircraft with [overlay.strip] shown, "
                'or the pictures in the corners ([overlay.inset] place = "corners")'
            )
        self.layout = layout
        if ins.show and ins.split and not self.layout.split:
            raise ValueError(
                "[overlay.inset] split needs a pursuit game: two aircraft scored as a pair"
            )
        if self.layout.split:  # the cockpit has half the frame: no small pictures
            self.insets = None
        shown = self.layout.any_cockpit or self.layout.split
        self.main_symbols = None
        if shown:
            system = "metric" if config.units == "metric" else "aviation"
            speed = None if config.speed_unit == "auto" else config.speed_unit
            if speed is None and system == "metric":
                speed = "m/s"  # as the overlay's own metric set
            self.main_symbols = Symbols(
                ins.main_symbols, layout.fov, units=system, speed_unit=speed
            )

        lab = config.label
        score_word, opp_word = looks.SCORE_WORD, looks.OPP_WORD
        if self.mixed:
            score_word, opp_word = score_word.capitalize(), opp_word.capitalize()
        style = lab.style
        if style == "auto":
            style = "tag" if self.strip is not None else "block"
        if style == "tag":
            if lab.identity == "stain":  # the capsule: the bare tag's text on the plates' glass
                tag = self._plate(BARE_TAG)
            else:
                tag = BARE_TAG if lab.backing == "shadow" else self._plate(TAG)
            self.label = TagLabel(scaled_look(tag, lab.size),
                                  self.measures.rule.win_s, lab.score,
                                  self.readouts.score_template(), lab.win,
                                  self.strip is None if lab.callsign is None else lab.callsign,
                                  lab.score_zero, lab.identity, score_word)  # fmt: skip
            self.lengths = tuple(lab.leaders or BLOCK_LEADERS)
        elif style == "chip":
            self.label = ChipLabel(scaled_look(CHIP, lab.size))
            self.lengths = CHIP.lengths if lab.leaders is None else tuple(lab.leaders)
        else:
            ro = self.readouts
            fields = list(lab.rows)
            if self.pair is None:
                fields = [f for f in fields if f != "off_angle"]
            self.label = BlockLabel(
                scaled_look(self._plate(BLOCK_LOOKS[style]), lab.size), fields,
                {f: ro.unit(f) for f in fields}, {f: ro.template(f) for f in fields}, lab.score,
                lab.opponent, self.measures.rule.win_s, lab.bar, (score_word, opp_word),
            )  # fmt: skip
            self.lengths = tuple(lab.leaders or BLOCK_LEADERS)
        los = config.line_of_sight
        self.readout = Readout(
            self._plate(READOUT_LOOKS[los.style]), self.units.range[1], self.units.speed[1],
            self.readouts.range_template(), self.readouts.closing_template(),
        )  # fmt: skip
        t = config.title
        self.title = TitleBlock(title_look(t.style, t.font, t.second_font()), t.text,
                                t.subtitle, t.cap, t.subtitle_cap)  # fmt: skip
        c = config.clock
        self.clock = Clock(clock_look(c.style, c.font), c.cap, c.decimals)
        self.cue = None  # the tempo cue: only in a scene with slow motion or holds
        if config.tempo.show and not self.tempo.identity:
            glass = {"glass": GLASS, "clear": CLEAR_GLASS}.get(config.plate)
            self.cue = TempoCue(config.tempo, self.tempo, self.clock, self.style, glass)
        self.keepouts = []
        self.strip_keepouts = []  # those of them that are the strip's plates
        x0, y0, x1, _ = self.safe
        if t.show and not self.title.empty:
            self.keepouts.append(_grow(self.title.box(x0, y0), SAFE_GAP))
        if c.show:
            self.clock_y0 = y0
            if t.show and not self.title.empty:  # first baselines level with each other
                self.clock_y0 = (
                    self.title.first_baseline(y0)
                    - self.clock.face.cap
                    - (self.clock.look.pad_y if self.clock.look.plate is not None else 0.0)
                )
            self.keepouts.append(_grow(self.clock.box(x1, self.clock_y0), SAFE_GAP))
        if self.strip is not None:
            self.strip_keepouts = [_grow(b, SAFE_GAP) for b in self._strip_plates()]
            self.keepouts += self.strip_keepouts
        if self.curves is not None:
            self.keepouts.append(_grow(self.curves.box(self.safe), SAFE_GAP))
        if self.insets is not None:
            self.keepouts += [_grow(b, SAFE_GAP) for _, b, _ in self.insets.boxes]
        if self.cue is not None:
            if self.strip is not None:  # captions and tape above the strip
                self.cue.lift = (
                    self.strip.look.height + SAFE_GAP + (8.0 if self.strip.layout == "bar" else 0.0)
                )
            if self.curves is not None:
                self.cue.lift = config.curves.height + SAFE_GAP
            ref = (0.0, 0.0, w / self.u, h / self.u)
            boxes = self.cue.boxes(self.safe, ref, self.clock_y0 if c.show else y0, c.show)
            self.keepouts += [_grow(b, SAFE_GAP) for b in boxes]
        self._plan: Plan | None = None
        self.plan_seconds = 0.0
        self.plan_cached = False
        self._fine_cache = None
        self._views: dict = {}
        self._layer: Layer | None = None
        # Planning works in reference pixels on a frame 1080 lines high.
        self.frame = self.picture
        ref = (round(REFERENCE_HEIGHT * pw / h), round(REFERENCE_HEIGHT))
        self.plan_projector = Projector(projector.aircraft, projector.origin, ref,
                                        projector.view, projector.keys)  # fmt: skip
        self.plan_projector._points = projector._points

    # --- what is drawn --------------------------------------------------------------

    @property
    def needs_coverage(self) -> bool:
        return self.config.trail.style in ("dots", "line", "ribbon") or (
            self.cue is not None and self.cue.needs_coverage
        )

    @property
    def draws_trails(self) -> bool:
        return self.config.trail.style in ("dots", "line", "ribbon", "none")

    def _has_readout(self) -> bool:
        los = self.config.line_of_sight
        if self.pair is None or not los.show:
            return False
        if los.readout == "auto":  # on the line unless the strip shows them
            return self.strip is None or self.strip.centre is None
        return bool(los.readout)

    def _plate(self, look):
        """``look`` with the plate ``[overlay] plate`` asks for."""
        if self.config.plate == "glass" or getattr(look, "glass", None) is None:
            return look
        return dataclasses.replace(
            look, glass=CLEAR_GLASS if self.config.plate == "clear" else None
        )

    def _mark_color(self, i: int) -> tuple[int, int, int, int]:
        """The marker's colour when aircraft ``i`` scores ([overlay.marker] color)."""
        if self.config.marker.color == "scorer":
            return rgba(self.members[i].color)
        return WHITE

    def _closed(self, i: int, t: float, p: float) -> float:
        """How far aircraft ``i``'s marker has closed in at pace ``p``:
        0 as its zone takes the opponent, 1 once ``close_time`` seconds of
        video at normal speed have passed."""
        over = self.config.marker.close_time
        start = self.measures.since(i, t)
        if over <= 0 or not np.isfinite(start):
            return 1.0
        return float(min(1.0, max(0.0, (p - self.tempo.pace(start)) / over)))

    def zone_boxes(self) -> tuple[tuple[float, float, float, float], ...]:
        """Every zone of the overlay the moving labels keep off (title, clock,
        strip, cockpit pictures, tempo captions), with the gap round them, in
        device units (-1..1, y up): what the automatic director keeps the
        aircraft clear of where it can."""
        w, h = self.size[0] / self.u, self.size[1] / self.u
        return tuple((2 * x0 / w - 1, 1 - 2 * y1 / h, 2 * x1 / w - 1, 1 - 2 * y0 / h)
                     for x0, y0, x1, y1 in self.keepouts)  # fmt: skip

    def camera_keepout(self):
        """What the framing cameras keep the aircraft out of
        (``camera.Keepout``): the cockpit pictures with a gap round them, in
        device units, as ``[overlay.inset] camera`` asks; None without
        pictures."""
        from flight_replay.scene.camera import Keepout

        if self.insets is None:
            return None
        w, h = self.size[0] / self.u, self.size[1] / self.u
        boxes = []
        for _, b, _ in self.insets.boxes:
            x0, y0, x1, y1 = _grow(b, SAFE_GAP)
            boxes.append((2 * x0 / w - 1, 1 - 2 * y1 / h, 2 * x1 / w - 1, 1 - 2 * y0 / h))
        return Keepout(tuple(boxes), self.config.inset.camera)

    def _tag_glass(self) -> bool:
        """Whether the labels at the aircraft are tags on plates of glass."""
        lab = self.label
        if not isinstance(lab, TagLabel) or lab.look.glass is None:
            return False
        return lab.identity == "stain" or lab.look.shadow is None

    def _strip_plates(self) -> list[Rect]:
        """The strip's plates (ref px): its one bar, or its panels and centre."""
        if self.strip.layout == "bar":
            return [self.strip.bar(self.safe)]
        return [b for b in self.strip.boxes(self.safe) if b]

    def _strip(self) -> tuple[Strip | None, Readouts | None]:
        """The bottom strip of a pursuit game and the readouts of its second system,
        or None where there is no game of exactly two aircraft (a third would
        have no panel), the strip is off or its panels do not fit side by
        side (its centre is left out where it does not fit). A quantity whose
        unit is the same in both systems (range in metres under metric
        seconds, say) is not shown twice."""
        st = self.config.strip
        if not st.show or self.pair is None or len(self.members) != 2:
            return None, None
        ro = self.readouts
        su = second_units(st.second, self.config.units)
        second = None
        if su is not None:
            second = Readouts(self.measures, su, self.config.digit_rate, self.tempo, self.mixed)

        def differs(a: str, b: str) -> bool:
            return a.strip().lower() != b.strip().lower()

        fields = list(st.rows)
        seconds = {}
        if second is not None:
            both = [f for f in fields if f in ("speed", "height")]
            seconds = {f: (second.unit(f), second.template(f)) for f in both
                       if differs(second.unit(f), ro.unit(f))}  # fmt: skip
        range_second = closing_second = None
        if second is not None and differs(su.range[1], self.units.range[1]):
            range_second = (su.range[1], second.range_template())
        if second is not None and differs(su.speed[1], self.units.speed[1]):
            closing_second = (su.speed[1], second.closing_template())
        callsigns = [self.members[i].callsign for i in self.pair]

        def make(with_centre: bool) -> Strip:
            centre = None
            if with_centre:
                centre = {
                    "range_unit": self.units.range[1], "speed_unit": self.units.speed[1],
                    "range_template": ro.range_template(),
                    "closing_template": ro.closing_template(),
                    "range_second": range_second, "closing_second": closing_second,
                }  # fmt: skip
            return Strip(self._plate(STRIP), fields, {f: ro.unit(f) for f in fields},
                         {f: ro.template(f) for f in fields}, seconds, callsigns,
                         centre, st.layout)  # fmt: skip

        strip = make(st.range)
        panels, centre = strip.fits(self.safe, SAFE_GAP)
        if not panels:
            return None, None
        if st.range and not centre:
            strip = make(False)
        return strip, second

    def _curves(self, flights) -> Curves | None:
        """The plate of ``[overlay.curves]``, or None where it is off."""
        cfg = self.config.curves
        if not cfg.show:
            return None
        if self.strip is not None or self.config.inset.show:
            raise ValueError(
                "[overlay.curves] needs the bottom of the frame to itself: set show = false in "
                "[overlay.strip] and [overlay.inset]"
            )
        keys = [mb.key for mb in self.members]
        if cfg.aircraft is not None and cfg.aircraft not in keys:
            raise ValueError(
                f"[overlay.curves] aircraft {cfg.aircraft!r} is not shown; the scene has "
                + ", ".join(keys)
            )
        flight = flights[0 if cfg.aircraft is None else keys.index(cfg.aircraft)]
        look = self._plate(CURVES)
        if self.config.plate == "clear":
            look = dataclasses.replace(look, glass=CURVES_CLEAR)
        curves = Curves(cfg, look, flight, self.duration, self.config.digit_rate, self.tempo)
        if not curves.fits(self.safe):
            raise ValueError("[overlay.curves] does not fit: the frame is too narrow for it")
        return curves

    def _draw_strip(self, pen: Pen, pace: float) -> None:
        ro, second = self.readouts, self.second
        panels = []
        for i in self.pair:
            mb = self.members[i]
            values = {f: ro.field(f, i, pace) for f in self.strip.fields}
            seconds = {f: second.field(f, i, pace) for f in self.strip.seconds}
            panels.append(Panel(mb.callsign, rgba(mb.color), values, seconds))
        centre = None
        c = self.strip.centre
        if c is not None:
            centre = {"range": ro.range_text(pace), "closing": ro.closing_text(pace)}
            if c["range_second"] is not None:
                centre["range_second"] = second.range_text(pace)
            if c["closing_second"] is not None:
                centre["closing_second"] = second.closing_text(pace)
        self.strip.draw(pen, self.u, self.safe, (panels[0], panels[1]), centre)

    def _role(self, mb: Member) -> str:
        """The small text after the callsign (``label.role``); none where it
        would only repeat the callsign."""
        role = {"pilot": mb.role, "name": mb.name, "none": ""}[self.config.label.role]
        return "" if role == mb.callsign else role

    def content(self, i: int, t: float, pace: float | None = None) -> Content:
        mb = self.members[i]
        role = self._role(mb)
        values = {}
        if isinstance(self.label, BlockLabel):
            for row in self.label.rows:
                for f in row:
                    values[f] = self.readouts.field(f, i, t if pace is None else pace)
        return Content(mb.callsign, role, rgba(mb.color), values, self.readouts.state(i, t))

    # --- planning ----------------------------------------------------------------------

    def _view(self, t: float):
        """The camera's view at pace ``t``, kept: planning reads each many times."""
        v = self._views.get(t)
        if v is None:
            v = self._views[t] = self.projector.view(t)
        return v

    def _label_content(self, i: int, t: float) -> Content:
        """What sizes a label: callsign, role and state (not the values)."""
        mb = self.members[i]
        return Content(mb.callsign, self._role(mb), rgba(mb.color), {}, self.readouts.state(i, t))

    def _anchor(self, xy: np.ndarray) -> np.ndarray:
        if self.config.label.offscreen == "edge":
            return edge_anchor(xy, self.frame)
        return xy

    def _labelled(self, xy: np.ndarray) -> bool:
        """Whether an aircraft drawn at ``xy`` (ref px; NaN: not drawn) has a label."""
        if not (self.config.label.show and np.isfinite(xy).all()):
            return False
        if self.config.label.offscreen == "edge":
            return True
        x0, y0, x1, y1 = self.frame
        return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)

    def geometry(self) -> Geometry:
        """What placement looks at on the planning grid, in reference pixels.
        Worked out with a projector of the reference size (1080 lines, the
        frame's aspect), so frames of any size share one plan. The grid is
        of pace (video time), so label moves keep their pace in slow motion."""
        p = self.plan_projector
        times = plan_times(self.pace_duration, self.cuts)
        flight = np.asarray(self.tempo.flight(times), float)
        t_n = len(times)
        views = [self._view(float(t)) for t in times]
        xy, pts, radius = p.arrays(flight, views)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # steps without the aircraft
            lo, hi = np.nanmin(pts, axis=2), np.nanmax(pts, axis=2)
        size = np.hypot(hi[..., 0] - lo[..., 0], hi[..., 1] - lo[..., 1])
        dt = 0.1
        tb = np.maximum(times - dt, 0.0)
        ta = np.minimum(times + dt, self.pace_duration)
        fb = np.asarray(self.tempo.flight(tb), float)
        fa = np.asarray(self.tempo.flight(ta), float)
        before = p.reference_points(fb, [self._view(float(t)) for t in tb])
        after = p.reference_points(fa, [self._view(float(t)) for t in ta])
        velocity = np.nan_to_num((after - before) / np.maximum(ta - tb, 1e-6)[None, :, None])
        a_n = len(self.members)
        anchors = np.full((a_n, t_n, 2), np.nan)
        specs = {}
        for i in range(a_n):
            shown = np.zeros(t_n, bool)
            for k in range(t_n):
                if self._labelled(xy[i, k]):
                    shown[k] = True
                    anchors[i, k] = self._anchor(xy[i, k])
            if self.config.label.show:
                spec = np.full((t_n, 3), np.nan)
                for k in np.nonzero(shown)[0]:
                    s = self.label.spec(self._label_content(i, float(flight[k])))
                    spec[k] = (s.width, s.height, s.anchor_y)
                specs[i] = spec
        los = np.full((t_n, 2, 2), np.nan)
        line = np.full((t_n, 2, 2), np.nan)
        markers = np.full((t_n, 2, 4), np.nan)
        gap = self.config.label.gap
        if self.pair is not None:
            a, b = self.pair
            for k in range(t_n):
                if not (np.isfinite(xy[a, k]).all() and np.isfinite(xy[b, k]).all()):
                    continue
                if self._los(float(times[k])):
                    seg = los_segment(_on(xy[a, k], pts[a, k]), _on(xy[b, k], pts[b, k]), gap)
                    if seg is not None:
                        los[k] = seg
                if self._has_readout():
                    part = clip_line(xy[a, k], xy[b, k], self.label_safe)
                    if part is not None:
                        line[k] = part
            if self.config.marker.show:
                pad = self.config.marker.pad
                for k in range(t_n):
                    for n, i in enumerate(scorers(self.readouts.states(float(flight[k])))):
                        o = self.measures.opponent(i)
                        if o is not None and np.isfinite(xy[o, k]).all():
                            half = radius[o, k] + pad
                            x, y = xy[o, k]
                            markers[k, n % 2] = (x - half, y - half, x + half, y + half)
        avoid = np.zeros((t_n, 0, 2))
        if self.draws_trails and self.config.trail.style != "none":
            avoid = self._avoid(flight, views)
        return Geometry(
            times, free_steps(times, self.cuts), xy, pts, size, velocity, anchors, specs, los,
            line, self.readout.size if self._has_readout() else None, self.pair,
            np.array(self.keepouts, float).reshape(-1, 4), self.label_safe, markers, avoid,
            self.lengths, gap,
        )  # fmt: skip

    def _avoid(self, times: np.ndarray, views) -> np.ndarray:
        """The last ``AVOID_S`` of each trail at each step (``times``: flight
        times of the steps), every 0.25 s, as seen at that step: (T, M, 2),
        NaN padded."""
        p = self.plan_projector
        rel = np.arange(0.0, AVOID_S, 0.25)
        m = len(rel)
        out = np.full((len(times), len(self.members) * m, 2), np.nan)
        for i in range(len(self.members)):
            ts = (times[:, None] - AVOID_S + rel[None]).ravel()
            ok = ts >= -1e-9
            ned, _ = p.poses(i, np.maximum(ts, 0.0))
            ned = ned.reshape(len(times), m, 3)
            ok = ok.reshape(len(times), m)
            for k, view in enumerate(views):
                px, _ = p.project(view, ned[k])
                px[~ok[k]] = np.nan
                out[k, i * m : (i + 1) * m] = px
        return out

    def _plan_times(self) -> tuple[float, float]:
        """``[overlay.placement] dwell`` and ``ease`` (video seconds) in
        seconds of pace, the planning grid's clock: times ``[output] speed``."""
        pl = self.config.placement
        return pl.dwell * self.tempo.speed, pl.ease * self.tempo.speed

    def plan_options(self) -> dict:
        """``plan``'s options from ``[overlay.placement]``, in pace: times
        ``[output] speed``, speeds divided by it."""
        pl = self.config.placement
        dwell, ease = self._plan_times()
        return {"dwell": dwell, "ease": ease, "cuts": self.cuts, "switch": pl.switch_cost,
                "speed": pl.max_speed / self.tempo.speed,
                "ramp": ACCEL_S * self.tempo.speed}  # fmt: skip

    def plan_key(self, g: Geometry) -> str:
        """What a plan depends on: the geometry, the placement options and the
        planner's own code."""
        import hashlib
        import inspect

        from flight_replay.scene.overlay import layer, placement

        h = hashlib.sha256()
        h.update(f"plan 3 {inspect.getsource(placement)}".encode())
        h.update(inspect.getsource(layer).encode())  # the drawn path is worked out here
        opts = self.plan_options()
        h.update(repr((sorted((k, v) for k, v in opts.items() if k != "cuts"), tuple(self.cuts),
                       self.config.placement.model_dump_json(), self.tempo.speed,
                       self.pace_duration)).encode())  # fmt: skip
        arrays = list(g.arrays())
        if self.config.placement.correction == "steady":
            # the drawn path reads the aircraft between the plan's steps as well
            arrays += [np.asarray(a, np.float64) for a in self._fine()]
            h.update(self.config.model_dump_json().encode())
            h.update(repr(self.members).encode())
        for a in arrays:  # exactly: any difference may change the plan
            a = np.ascontiguousarray(a, np.float64)
            h.update(repr(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()[:32]

    def plan(self) -> Plan:
        """Plan labels and readout over the whole file (once; kept in the cache)."""
        if self._plan is None:
            import pickle

            from flight_replay.cache import cache_root

            t0 = time.perf_counter()
            g = self.geometry()
            pl = self.config.placement
            path = None
            if pl.cache:
                path = cache_root() / "overlay" / f"plan-{self.plan_key(g)}.pickle"
                try:
                    with open(path, "rb") as f:
                        self._plan = pickle.load(f)
                    self.plan_cached = True
                except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
                    self._plan = None
            if self._plan is None:
                self._plan = plan(g, **self.plan_options())
                if pl.correction == "steady":
                    self._plan.drawn = self.drawn(self._plan)
                if path is not None:
                    from flight_replay.outputs import write_atomic

                    # whole or not at all, no partial file left behind; none: plan again
                    with contextlib.suppress(OSError):
                        write_atomic(path, pickle.dumps(self._plan))
            self.plan_seconds = time.perf_counter() - t0
            self._fine_cache = None  # no longer needed: the plan holds the drawn path
        return self._plan

    # --- where blocks are drawn ---------------------------------------------------------

    def _raw(self, t: float, pace: float, on: list[OnScreen], pl: Plan) -> dict:
        """Each block where the plan puts it at flight time ``t`` and pace
        ``pace``, before any correction (ref px): key -> (box, where it hangs
        from, bar on the left)."""
        out = {}
        gap = self.config.label.gap
        for i, track in pl.labels.items():
            if i >= len(on) or not on[i].visible or not self._labelled(on[i].xy):
                continue
            angle, length = track.at(pace)
            anchor = self._anchor(on[i].xy)
            u = unit_vector(angle)
            spec = self.label.spec(self._label_content(i, t))
            box, _, _ = label_box(anchor, reach(on[i].points, anchor, u), angle, length, spec,
                                  gap)  # fmt: skip
            out[i] = (np.array(box), anchor, float(u[0]) >= 0)
        if pl.readout is not None and self._has_readout():
            a, b = on[self.pair[0]], on[self.pair[1]]
            if a.visible and b.visible:
                line = clip_line(a.xy, b.xy, self.label_safe)
                if line is not None:
                    along, level = pl.readout.at(pace)
                    rbox = readout_box(line[0], line[1], along, level, self.readout.size)
                    out["readout"] = (np.array(rbox), (line[0] + line[1]) / 2, False)
        return out

    def _fine(self):
        """The drawn path's grid (pace, every 1/30 s of video, plus the moment
        before each cut) and the aircraft on it: times, a cut before each
        step, flight times, and the reference projector's points (worked out
        once: the plan's key reads them too)."""
        if self._fine_cache is None:
            step = DRAWN_STEP_S * self.tempo.speed
            end = self.pace_duration
            cuts = [c for c in self.cuts if 0 < c < end]
            grid_t = np.arange(0.0, end, step)
            for c in cuts:  # a cut replaces the grid's steps beside it
                grid_t = grid_t[np.abs(grid_t - c) >= 0.5 * step]
            times = np.unique(np.concatenate([grid_t, [end], cuts, [c - CUT_EPS for c in cuts]]))
            times = times[(times >= 0) & (times <= end)]
            after_cut = np.zeros(len(times), bool)
            for c in cuts:
                after_cut[np.searchsorted(times, c)] = True
            flight = np.asarray(self.tempo.flight(times), float)
            views = [self.projector.view(float(t)) for t in times]
            xy, pts, radius = self.plan_projector.arrays(flight, views)
            self._fine_cache = (times, after_cut, flight, xy, pts, radius)
        return self._fine_cache

    def drawn(self, pl: Plan) -> Drawn:
        """Where every block is drawn over the whole file, worked out once
        before drawing on a grid of 1/30 s of video (plus the moment before
        each cut), so a frame depends on its time alone.

        For each block in turn (twice round, each seeing where the others
        are drawn) ``glide`` finds the cheapest way through the grid of its
        offsets from where it hangs: near the place the plan gives it, never
        over an aircraft, another block, a marker square or the title
        and clock, nor out of the safe area where it can help it, and moving
        at most ``max_speed``. Knowing what comes, it sets off in time to go
        round what would cover it. The way found is smoothed (``smooth_runs``)
        so the block eases from cell to cell.

        At a cut, with ``cut = "hold"``, a block keeps its screen position
        unless that is dear (``GLIDE_JUMP``: something under it there, or a
        long way back to its place) and glides on from there; a block that
        does not hold fades (``fade``), or jumps (``jump``).

        The grid is of pace, independent of the frame rate and size, and
        uses the reference projector, as the plan does."""
        cfg = self.config.placement
        speed_out = self.tempo.speed
        times, after_cut, flight, xy, pts, radius = self._fine()
        n = len(times)
        keys = [*sorted(pl.labels), *(["readout"] if pl.readout is not None else [])]
        target = {k: np.full((n, 2), np.nan) for k in keys}
        refs = {k: np.full((n, 2), np.nan) for k in keys}
        sizes = {k: np.full((n, 2), np.nan) for k in keys}
        points, squares, lines = [], [], []
        for k in range(n):
            on = []
            for a in range(len(self.members)):
                ok = np.isfinite(xy[a, k]).all()
                pts_a = pts[a, k][np.isfinite(pts[a, k]).all(axis=1)] if ok else np.zeros((0, 2))
                on.append(OnScreen(self.members[a].key, xy[a, k], 1.0 if ok else math.nan, pts_a,
                                   float(radius[a, k]) if ok else 0.0))  # fmt: skip
            t = float(flight[k])
            for key, (box, ref, _) in self._raw(t, float(times[k]), on, pl).items():
                target[key][k] = box[:2] - ref
                refs[key][k] = ref
                sizes[key][k] = box[2:] - box[:2]
            points.append([o.points for o in on if o.visible])
            seg = None
            if self.pair is not None and self._los(float(times[k])):
                seg = los_segment(on[self.pair[0]], on[self.pair[1]], self.config.label.gap)
            if seg is not None:
                m = max(2, math.ceil(float(np.linalg.norm(seg[1] - seg[0])) / GLIDE_LINE_STEP) + 1)
                seg = seg[0] + np.linspace(0.0, 1.0, m)[:, None] * (seg[1] - seg[0])
            lines.append(seg)
            squares.append([_grow(q, 1.0) for q in self.squares(t, on)])
        cell = cfg.max_speed * DRAWN_STEP_S / math.sqrt(2)  # a diagonal step at full speed
        keepouts = [tuple(r) for r in self.keepouts]
        offsets = {k: target[k].copy() for k in keys}
        fresh = {k: np.zeros(n, bool) for k in keys}
        for _ in range(2):
            for key in keys:
                if not np.isfinite(target[key]).any():
                    continue
                grid = OffsetGrid.around(target[key], cell)
                others = [refs[o] + offsets[o] for o in keys if o != key]
                other_sizes = [sizes[o] for o in keys if o != key]
                hold = [None] * n
                rest = {}  # the shift that holds a block, less the cells it takes on the grid
                if cfg.cut == "hold":
                    for k in np.nonzero(after_cut)[0]:
                        before, now = refs[key][k - 1], refs[key][k]
                        if np.isfinite(before).all() and np.isfinite(now).all():
                            d = (before - now) / cell
                            hold[k] = (round(d[1]), round(d[0]))
                            rest[k] = (d - np.round(d)) * cell

                def costs(k, key=key, grid=grid, others=others, other_sizes=other_sizes):
                    if not np.isfinite(target[key][k]).all():
                        return None
                    # a square that comes or goes between steps is kept clear at both
                    near = [k]
                    if k > 0 and not after_cut[k]:
                        near.append(k - 1)
                    if k + 1 < n and not after_cut[k + 1]:
                        near.append(k + 1)
                    rects = keepouts + [q for j in near for q in squares[j]]
                    for o, sz in zip(others, other_sizes, strict=True):
                        if np.isfinite(o[k]).all():  # where the other box is drawn
                            b = _inside(np.concatenate([o[k], o[k] + sz[k]]), self.label_safe)
                            rects.append(_grow(tuple(b), SETTLE_GAP))
                    return glide_costs(grid, refs[key][k], sizes[key][k], target[key][k],
                                       points[k], rects, self.label_safe,
                                       None if key == "readout" else lines[k])  # fmt: skip

                found, fresh[key] = glide(grid, costs, n, after_cut, hold)
                offsets[key] = smooth_runs(found, fresh[key] | after_cut)
                for k, r in rest.items():  # a held block keeps its screen position exactly
                    if not fresh[key][k]:
                        e = k + 1
                        while e < n and not after_cut[e] and np.isfinite(found[e]).all():
                            e += 1
                        offsets[key][k:e] += r * _fall(e - k, GLIDE_SMOOTH * 6)[:, None]
        fades: dict = {k: [] for k in keys}
        if cfg.cut != "jump":
            for key in keys:
                for k in np.nonzero(after_cut & fresh[key])[0]:
                    fades[key].append(float(times[k]))
        return Drawn(times, after_cut, offsets, fades, cfg.fade * speed_out)

    def placed(self, t: float, on: list[OnScreen], pace: float | None = None):
        """Label boxes, leaders and the readout box at flight time ``t`` and
        pace ``pace`` (default ``t``) (ref px), settled inside the safe area,
        off the title and clock and off each other."""
        pace = t if pace is None else pace
        pl = self.plan()
        gap = self.config.label.gap
        raw = self._raw(t, pace, on, pl)
        labels = {k: (v[0], v[1], v[2]) for k, v in raw.items() if k != "readout"}
        rbox = raw["readout"][0] if "readout" in raw else None
        squares = self.squares(t, on)
        if pl.drawn is not None:  # correction = "steady": where the drawn path has it
            settled = {}
            for key, (box, ref, _) in raw.items():
                off = pl.drawn.offset(key, pace)
                if off is not None:
                    box = np.concatenate([ref + off, ref + off + (box[2:] - box[:2])])
                settled[key] = _inside(box, self.label_safe)
        else:  # correction = "shortest": each frame on its own
            boxes = {key: v[0] for key, v in raw.items()}
            seg = None
            if self.pair is not None and self._los(pace):
                seg = los_segment(on[self.pair[0]], on[self.pair[1]], self.config.label.gap)
            resting = [i for i in labels if not pl.labels[i].evaluate([pace])[1][0]]
            settled = settle(boxes, self.label_safe, self.keepouts, squares=squares,
                             aircraft=[o.points for o in on if o.visible], line=seg,
                             off_line=resting)  # fmt: skip
        # the leader is drawn to the box where it is drawn, settled
        for i, (_, anchor, bar_left) in labels.items():
            start, end = leader(anchor, on[i].points, settled[i], gap,
                                own_square(on[i].xy, squares))  # fmt: skip
            labels[i] = (tuple(float(v) for v in settled[i]), start, end, bar_left)
        if rbox is not None:
            rbox = tuple(float(v) for v in settled["readout"])
        return labels, rbox

    def alphas(self, pace: float, keys) -> dict:
        """Opacity of each block of ``keys`` at ``pace`` that is fading at a
        cut (the others are opaque)."""
        drawn = self.plan().drawn
        if drawn is None:
            return {}
        out = {k: drawn.alpha(k, pace) for k in keys}
        return {k: a for k, a in out.items() if a < 1.0}

    def squares(self, t: float, on: list[OnScreen]) -> list[tuple]:
        """The marker squares drawn at ``t`` (ref px)."""
        out = []
        if self.pair is not None and self.config.marker.show:
            for i in scorers(self.readouts.states(t)):
                o = self.measures.opponent(i)
                if o is not None and on[o].visible:
                    half = on[o].radius + self.config.marker.pad
                    x, y = on[o].xy
                    out.append((x - half, y - half, x + half, y + half))
        return out

    # --- drawing ---------------------------------------------------------------------

    def draw(self, frame: np.ndarray, p: float, coverage: np.ndarray | None = None,
             pictures: dict | None = None) -> np.ndarray:  # fmt: skip
        """Draw the overlay over ``frame`` (H, W, 4) uint8 RGBA for the frame
        at pace ``p`` (the flight time unless the scene has tempo or holds).
        ``pictures``: the cockpit pictures of ``insets`` (aircraft index ->
        ``CockpitPicture``), made by the renderer."""
        return self.paint(frame, self.prepare(p), coverage, pictures)

    def _los(self, pace: float) -> bool:
        """Whether the line of sight is drawn at ``pace``: between the pair,
        not from inside one's cockpit."""
        return self.config.line_of_sight.show and not self.layout.cockpit_at(pace)

    def _main_symbols(self, canvas, t: float, at: tuple[float, float],
                      size: tuple[int, int]) -> None:  # fmt: skip
        """The HUD over the large cockpit picture: its place ``at`` (frame px)
        and ``size``, for the aircraft ``layout.whose`` at flight time ``t``."""
        from flight_replay.scene.layout import pose_at

        tracks = self.projector.tracks
        if self.layout.split:  # the right half is blank outside its data: no HUD there either
            here, _ = tracks.subjects[self.layout.whose].pose(np.array([t]))
            if not np.isfinite(here).all():
                return
        ned, rot, vel = pose_at(tracks, self.layout.whose, t)
        if not (np.isfinite(ned).all() and np.isfinite(rot).all() and np.isfinite(vel).all()):
            return  # a gap in its data: the outside view shows (main_view)
        i, m = self.layout.whose, self.measures
        nose = rot[:, 0]
        values = {"airspeed.ias": m.at(m.speed[i], t), "alt.amsl": m.at(m.height[i], t),
                  "heading": float(np.arctan2(nose[1], nose[0]))}  # fmt: skip
        lay = self.layout
        eye, looking = lay.camera(ned, rot)  # a mounted camera's: the horizon stays true
        if lay.symbols == "viewfinder":
            from flight_replay.scene.cockpit import seen_from
            from flight_replay.scene.overlay.inset import viewfinder

            others = [(j, s.pose(np.array([t]))[0][0], s.radius)
                      for j, s in enumerate(tracks.subjects) if j != i]  # fmt: skip
            seen = seen_from(eye, looking, lay.fov, size[0] / size[1], others)
            colors = {j: rgba(mb.color) for j, mb in enumerate(self.members)}
            pen = Pen(canvas, self.style)
            rect = (at[0], at[1], at[0] + size[0], at[1] + size[1])
            viewfinder(pen, rect, INSET.line * self.u, seen, colors)
            pen.flush()
            return
        if lay.symbols == "none":
            return
        canvas.save()
        canvas.translate(*at)
        canvas.clipRect(skia.Rect.MakeWH(*size))
        self.main_symbols.draw(canvas, size, self.u, looking, vel, values)
        canvas.restore()

    def prepare(self, p: float) -> Prepared:
        """Everything the overlay at pace ``p`` draws, worked out without the
        frame (so while the GPU renders it): ``paint`` then draws it."""
        u = self.u
        cfg = self.config
        t = float(self.tempo.flight(p))
        view = self.projector.view(p)
        on_px = self.projector.at(t, view)
        on = [scaled(o, 1.0 / u) for o in on_px]
        labels, rbox = self.placed(t, on, p)
        states = self.readouts.states(t)
        seg = None
        if self.pair is not None and self._los(p):
            seg = los_segment(on[self.pair[0]], on[self.pair[1]], cfg.label.gap)
        marks = []
        if self.pair is not None and cfg.marker.show:
            for i in scorers(states):
                other = self.measures.opponent(i)
                if other is not None and on_px[other].visible:
                    marks.append((on_px[other], self._closed(i, t, p), self._mark_color(i)))
        readout = None
        if rbox is not None:
            readout = (self.readouts.range_text(p), self.readouts.closing_text(p))
        contents = {i: self.content(i, t, p) for i in labels} if cfg.label.show else {}
        trails = []
        if cfg.trail.style in ("dots", "line", "ribbon"):  # not the cockpit's own, seen from it
            trails = self._trail_marks(t, view, self.layout.hidden(p))
        keys = [*labels, *(["readout"] if rbox is not None else [])]
        alphas = self.alphas(p, keys)
        return Prepared(t, p, labels, rbox, seg, marks, readout, contents, trails, alphas)

    def paint(self, frame: np.ndarray, p: Prepared, coverage: np.ndarray | None = None,
              pictures: dict | None = None):  # fmt: skip
        """Draw what ``prepare`` worked out over ``frame`` (H, W, 4) uint8 RGBA
        (``pictures``: as ``draw`` takes them)."""
        if not frame.flags.writeable or not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame).copy()
        if self.cue is not None:
            self.cue.picture(frame, p.pace, coverage)
        u = self.u
        cfg = self.config
        surface = skia.Surface(frame)
        canvas = surface.getCanvas()
        alphas = p.alphas or {}
        # what a block hides under it fades with the block: (frame rect, opacity)
        plates = []
        under = cfg.trail.plates == "under"  # glass is not cut round: the trails run under it
        if not (under and self._tag_glass()):
            plates = [(scale_rect(b, u), alphas.get(i, 1.0)) for i, (b, *_) in p.labels.items()
                      if alphas.get(i, 1.0) > 0]  # fmt: skip
        # the strip's plates cut the trails as the blocks' do
        if self.strip is not None and not (under and self.strip.look.glass is not None):
            plates += [(scale_rect(b, u), 1.0) for b in self._strip_plates()]
        r_alpha = alphas.get("readout", 1.0)
        if p.rbox is not None and self.readout.look.plate is not None and r_alpha > 0:
            plates.append((scale_rect(p.rbox, u), r_alpha))
        split = self.layout.split
        if split:  # the aircraft's marks stay in the outside view's half
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(*scale_rect(self.picture, u)))
        if p.trails:
            self._trails(canvas, p.t, p.trails, coverage, plates)
        pen = Pen(canvas, self.style)
        if self.config.plate == "clear":
            pen.plain_shadow = CLEAR_TEXT_SHADOW
        if self.main_symbols is not None and self.layout.cockpit_at(p.pace):  # the HUD
            self._main_symbols(canvas, p.t, (0, 0), self.size)
        if p.seg is not None:
            if p.rbox is None or r_alpha >= 1.0:
                draw_line_of_sight(pen, u, p.seg, p.rbox, self.readout.look)
            else:  # the readout fades: the line shows through it as much
                draw_line_of_sight(pen, u, p.seg, None if r_alpha <= 0 else p.rbox,
                                   self.readout.look)  # fmt: skip
                pen.flush()
                if r_alpha > 0:
                    pad = 0.0 if self.readout.look.plate is not None else 12 * u
                    canvas.save()
                    canvas.clipRect(skia.Rect.MakeLTRB(*_grow(scale_rect(p.rbox, u), pad)))
                    with pen.opacity(1.0 - r_alpha):
                        draw_line_of_sight(pen, u, p.seg, None, self.readout.look)
                        pen.flush()
                    canvas.restore()
        for mark, closed, color in p.marks:
            draw_marker(pen, u, mark.xy, mark.radius, cfg.marker.pad,
                        cfg.marker.style, closed, color)  # fmt: skip
        pen.flush()
        if p.rbox is not None and alphas.get("readout", 1.0) > 0:
            with pen.opacity(alphas.get("readout", 1.0)):
                self.readout.draw(pen, u, p.rbox, *p.readout)
                pen.flush()
        for i, (box, start, end, bar_left) in p.labels.items():
            if i in p.contents and alphas.get(i, 1.0) > 0:
                with pen.opacity(alphas.get(i, 1.0)):
                    self.label.draw(pen, u, box, bar_left, start, end, p.contents[i])
                    pen.flush()
        if split:
            pen.flush()
            canvas.restore()
            w, h = self.size
            x = self.picture[2] * u
            self._main_symbols(canvas, p.t, (x, 0), (w - round(x), h))
        if self.strip is not None:
            self._draw_strip(pen, p.pace)
            pen.flush()
        if self.curves is not None:
            self.curves.draw(pen, u, self.safe, p.pace)
        if self.insets is not None and pictures:
            names = {i: mb.callsign for i, mb in enumerate(self.members)}
            colors = {i: rgba(mb.color) for i, mb in enumerate(self.members)}
            positions = None  # the line of sight in the small outside picture
            tracks = self.projector.tracks
            if self.layout.cockpit_at(p.pace) and tracks is not None and cfg.line_of_sight.show:
                # where each is drawn: NaN outside its data (no line to where it is not)
                positions = np.stack([tracks.subjects[i].pose(np.array([p.t]))[0][0]
                                      for i in self.pair])  # fmt: skip
            self.insets.draw(pen, u, pictures, names, colors, positions)
        x0, y0, x1, _ = self.safe
        if cfg.title.show and not self.title.empty:
            self.title.draw(pen, u, x0, y0)
        if self.cue is not None:  # first: its tab's plate goes under the clock
            self.cue.draw(pen, u, p.pace, self.safe, x1, self.clock_y0 if cfg.clock.show else y0,
                          cfg.clock.show)  # fmt: skip
            pen.flush()
        if cfg.clock.show:
            self.clock.draw(pen, u, x1, self.clock_y0, p.t)
        pen.flush()
        return frame

    def _trail_marks(self, t: float, view, hidden=()) -> list:
        """Each trail at ``t``: (member, length, line px, dots px, dot times);
        none for the aircraft ``hidden``."""
        cfg = self.config.trail
        marks = []
        for i, mb in enumerate(self.members):
            length = mb.trail_s if cfg.length is None else cfg.length
            if length <= 0 or i in hidden:
                continue
            # samples at fixed flight times (not relative to t), so the line
            # does not shimmer as it is redrawn frame after frame
            step = TRAIL_STEP_S
            grid = np.arange(np.ceil(max(0.0, t - length) / step - 1e-9), np.floor(t / step) + 1)
            times = np.unique(np.concatenate([[max(0.0, t - length)], grid * step, [t]]))
            times = times[(times >= max(0.0, t - length)) & (times <= t)]
            line = self.projector.track(i, times, view)
            dots = dot_t = None
            if cfg.style == "dots":
                first = np.ceil((t - length) / cfg.every - 1e-9) * cfg.every
                dot_t = np.arange(first, t + 1e-9, cfg.every)
                dot_t = dot_t[(dot_t >= 0) & (dot_t > t - length)]
                dots = self.projector.track(i, dot_t, view)
            marks.append((mb, length, line, dots, dot_t))
        return marks

    def _fixed_cuts(self) -> list[Rect]:
        """Where the trails are cut whatever the frame (pixels): the title,
        the clock, the cockpit pictures and the other fixed blocks, and the
        strip unless the trails run under its glass."""
        keep = self.keepouts
        under = self.config.trail.plates == "under"
        if under and self.strip is not None and self.strip.look.glass is not None:
            keep = [r for r in keep if r not in self.strip_keepouts]
        return [scale_rect(_grow(r, -SAFE_GAP + 6), self.u) for r in keep]

    def _trails(self, canvas, t, marks, coverage, plates) -> None:
        cfg = self.config.trail
        u = self.u
        w, h = self.size
        points = [m[2] for m in marks] + [m[3] for m in marks if m[3] is not None]
        points = np.concatenate(points) if points else np.zeros((0, 2))
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return
        m = 12 * u
        lo, hi = points.min(axis=0) - m, points.max(axis=0) + m
        box = (math.floor(max(lo[0], 0)), math.floor(max(lo[1], 0)),
               math.ceil(min(hi[0], w)), math.ceil(min(hi[1], h)))  # fmt: skip
        if box[2] <= box[0] or box[3] <= box[1]:
            return
        fixed = self._fixed_cuts()
        cuts = [_grow(r, 6 * u) for r, _ in plates] + fixed
        fading = [(_grow(r, 6 * u), a) for r, a in plates if a < 1.0]

        def draw_marks(pen: Pen) -> None:
            for mb, length, line, dots, dot_t in marks:
                color = rgba(mb.color)
                if cfg.style == "dots":
                    draw_dots_trail(pen, u, line, dots, t - dot_t, length, color)
                elif cfg.style == "line":
                    draw_line_trail(pen, u, line, color)
                else:
                    draw_ribbon_trail(pen, u, line, color)
            pen.flush()

        # Away from the aircraft (most of their box) the trails are drawn
        # straight onto the frame, clipped off the plates; only the tiles the
        # aircraft touch go through a layer that the aircraft's coverage cuts
        # before it is laid over the frame.
        under = cut_tiles(box, coverage)
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(*box))
        if not under.isEmpty():
            canvas.clipRegion(under, skia.ClipOp.kDifference)
        for r in cuts:
            canvas.clipRect(skia.Rect.MakeLTRB(*r), skia.ClipOp.kDifference, True)
        draw_marks(Pen(canvas, self.style))
        canvas.restore()
        # under a block that fades the trails show through as much as it is gone
        for r, a in fading:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(*box))
            canvas.clipRect(skia.Rect.MakeLTRB(*r))
            if not under.isEmpty():  # never over an aircraft
                canvas.clipRegion(under, skia.ClipOp.kDifference)
            for f in fixed:
                canvas.clipRect(skia.Rect.MakeLTRB(*f), skia.ClipOp.kDifference, True)
            pen = Pen(canvas, self.style)
            with pen.opacity(1.0 - a):
                draw_marks(pen)
            canvas.restore()
        if under.isEmpty():
            return
        if self._layer is None:  # made once: a frame's worth of pixels is costly to make
            self._layer = Layer(w, h, self.style)
        layer = self._layer
        b = under.getBounds()
        layer.reset((b.left(), b.top(), b.right(), b.bottom()))
        layer.pen.canvas.clipRegion(under)
        draw_marks(layer.pen)
        layer.cut(coverage)
        layer.cut_rects(cuts)
        canvas.save()
        canvas.clipRegion(under)
        layer.draw_onto(canvas)
        canvas.restore()


def _grow(r, d):
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


def cut_tiles(box, coverage: np.ndarray | None, tile: int = CUT_TILE) -> skia.Region:
    """The tiles of the frame (squares of ``tile`` px on a grid from its
    corner) inside ``box`` (x0, y0, x1, y1) where the ``coverage`` mask (H, W)
    is not zero."""
    region = skia.Region()
    if coverage is None:
        return region
    x0, y0, x1, y1 = (int(v) for v in box)
    tx0, ty0 = x0 // tile, y0 // tile
    if x1 <= x0 or y1 <= y0:
        return region
    part = coverage[ty0 * tile : y1, tx0 * tile : min(x1 + -x1 % tile, coverage.shape[1])]
    step = tile
    if tile % 8 == 0 and part.shape[1] % 8 == 0 and part.strides[1] == 1:
        part, step = part.view(np.uint64), tile // 8  # eight pixels at a time
    rows = np.bitwise_or.reduceat(part, np.arange(0, part.shape[0], tile), axis=0)
    used = np.bitwise_or.reduceat(rows, np.arange(0, part.shape[1], step), axis=1) > 0
    for j, i in zip(*np.nonzero(used), strict=True):
        x, y = (tx0 + int(i)) * tile, (ty0 + int(j)) * tile
        region.op(skia.IRect.MakeLTRB(max(x, x0), max(y, y0), min(x + tile, x1), min(y + tile, y1)),
                  skia.Region.kUnion_Op)  # fmt: skip
    return region
