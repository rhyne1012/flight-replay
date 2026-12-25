"""The scene's 2D overlay: measurement, held digits, states, placement, drawing.

Everything here is synthetic. Measurement is checked against hand-computed
values on straight and circling tracks. Placement and drawing use two
aircraft on crossing circles seen by a fit camera; they need no GPU (the
projection and the plan are plain numpy, drawing is skia), except the
reference images and the frame-equals-clip check on rendered frames, which
take the ``gpu`` fixture.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from flight_replay.scene.overlay.config import LABEL_ROWS, OverlayConfig
from flight_replay.scene.overlay.hold import Held, counter, hold
from flight_replay.scene.overlay.measure import KT_MS, Craft, Measures, load_factor
from flight_replay.scene.overlay.state import (
    AMBER,
    GREEN,
    MINUS,
    _widest,
    bar_colors,
    craft_state,
    decimal,
    signed,
    units,
    whole,
)
from flight_replay.scene.scoring import ScoringRule, in_zone, nose_axis, off_angle

G = 9.80665
BLUE = (0, 114, 178, 255)


# --- the scoring rule --------------------------------------------------------------


def test_nose_axis_and_off_angle():
    assert np.allclose(nose_axis(np.array(0.0), np.array(0.0)), [1, 0, 0])
    assert np.allclose(nose_axis(np.array(0.0), np.radians(90.0)), [0, 1, 0], atol=1e-12)
    assert np.allclose(nose_axis(np.radians(30.0), np.array(0.0)), [math.cos(math.pi / 6), 0,
                       -0.5])  # fmt: skip
    nose = np.array([1.0, 0.0, 0.0])
    assert off_angle(nose, np.array([10.0, 0.0, 0.0])) == pytest.approx(0.0)
    assert off_angle(nose, np.array([10.0, 10.0, 0.0])) == pytest.approx(45.0)
    assert off_angle(nose, np.array([-3.0, 0.0, 0.0])) == pytest.approx(180.0)
    assert off_angle(nose, np.array([0.0, 0.0, -5.0])) == pytest.approx(90.0)
    assert np.isnan(off_angle(nose, np.zeros(3)))


def test_zone_boundaries():
    """Strictly inside the half angle; range inclusive at both ends."""
    rule = ScoringRule()
    off = np.array([9.99, 10.0, 5.0, 5.0, 5.0, 5.0, np.nan])
    d = np.array([30.0, 30.0, 20.0, 40.0, 19.99, 40.01, 30.0])
    assert in_zone(off, d, rule).tolist() == [True, False, True, True, False, False, False]


# --- measurement --------------------------------------------------------------------


class FakeFlight:
    """Just enough of FlightData for ``Measures``: named channels on one time base."""

    def __init__(self, t: np.ndarray, channels: dict[str, np.ndarray]) -> None:
        self.t = t
        self.channels = channels

    def has(self, name: str) -> bool:
        return name in self.channels

    def sample_many(self, times, names):
        return {n: np.interp(times, self.t, self.channels[n]) for n in names}

    def __getitem__(self, name):
        class _S:
            t = self.t

        return _S()


def straight(t, north0, speed, alt):
    """Level flight due north: NED positions and level attitudes."""
    ned = np.stack([north0 + speed * t, np.zeros_like(t), np.full_like(t, -alt)], axis=-1)
    rot = np.repeat(np.eye(3)[None], len(t), axis=0)
    return ned, rot


def chase_measures(source="auto", file_channels=None) -> Measures:
    """A (20 m/s, 100 m up) behind B (15 m/s, 100 m up), 30 m apart at t = 0."""
    t = np.arange(0, 4.001, 0.1)
    crafts = []
    for key, north0, speed in (("A", 0.0, 20.0), ("B", 30.0, 15.0)):
        ch = {"lat": t}
        if file_channels:
            ch.update(file_channels[key])
        crafts.append(
            Craft(key, FakeFlight(t, ch), lambda ts, n=north0, s=speed: straight(ts, n, s, 100.0))
        )
    return Measures(crafts, 4.0, pair=(0, 1), source=source)


def test_measures_by_hand():
    m = chase_measures()
    i = m.index(1.0)
    assert m.speed[0, i] == pytest.approx(20.0)
    assert m.speed[1, i] == pytest.approx(15.0)
    assert m.height[0, i] == pytest.approx(100.0)
    assert m.range[i] == pytest.approx(25.0)  # 30 - (20 - 15) * 1
    assert m.closing[i] == pytest.approx(5.0)  # the range shrinks at 5 m/s
    assert m.off[0, i] == pytest.approx(0.0)  # B dead ahead of A
    assert m.off[1, i] == pytest.approx(180.0)  # A dead astern of B
    assert m.g[0, m.index(2.0)] == pytest.approx(1.0)  # level flight
    assert np.isnan(m.g[0, 0])  # not measurable at the start of the data
    # The range is 20..30 m from 0 to 2 s: A scores, B never does.
    assert m.score_source == "computed"
    assert m.scoring[0, m.index(1.0)] and not m.scoring[0, m.index(2.5)]
    assert not m.scoring[1].any()
    assert m.at(m.score[0], 3.0) == pytest.approx(2.05, abs=0.051)
    assert m.won(0, 1.1) and not m.won(0, 0.9) and not m.won(1, 3.0)


def test_scoring_from_the_file_and_its_errors():
    t = np.arange(0, 4.001, 0.1)
    file = {
        "A": {"user.Scoring": (t < 0.5).astype(float), "user.ScoreTime": np.minimum(t, 0.5)},
        "B": {"user.Scoring": np.zeros_like(t), "user.ScoreTime": np.zeros_like(t)},
    }
    m = chase_measures("auto", file)
    assert m.score_source == "file"
    assert m.at(m.score[0], 3.0) == pytest.approx(0.5)
    assert chase_measures("computed", file).score_source == "computed"
    with pytest.raises(ValueError, match=r"user\.Scoring"):
        chase_measures("file")


def test_load_factor_in_a_steady_turn():
    """A level turn at 20 m/s on a 40 m radius: a = 10 m/s^2, bank atan(a / g),
    load factor sqrt(1 + (a / g)^2)."""
    v, r = 20.0, 40.0
    a = v * v / r
    bank = math.atan(a / G)
    t = np.arange(0, 6.001, 0.1)
    psi = v / r * t
    ned = np.stack([r * np.sin(psi), r * (1 - np.cos(psi)), np.full_like(t, -50.0)], axis=-1)
    rot = []
    for p in psi:
        cz, sz = math.cos(p), math.sin(p)
        cx, sx = math.cos(bank), math.sin(bank)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rot.append(rz @ rx)
    n = load_factor(t, ned, np.array(rot))
    inside = np.isfinite(n)
    assert inside.sum() == len(t) - 8  # 0.4 s at each end cannot be measured
    assert np.allclose(n[inside], math.sqrt(1 + (a / G) ** 2), atol=0.01)


def test_load_factor_not_across_a_gap():
    t = np.concatenate([np.arange(0, 2.0, 0.1), np.arange(3.0, 5.0, 0.1)])
    ned, rot = straight(t, 0.0, 20.0, 100.0)
    n = load_factor(t, ned, rot)
    assert np.isnan(n[(t > 1.65) & (t < 3.25)]).all()
    assert np.allclose(n[(t > 0.4) & (t < 1.55)], 1.0)


# --- held digits ------------------------------------------------------------------------


def test_hold_keeps_the_last_digit_still():
    """A value wandering by less than the band keeps its digits."""
    v = 120.0 + 0.45 * np.sin(np.arange(40))
    assert set(hold(v, 1.0).tolist()) == {120.0}
    assert hold(np.array([10.0, 10.55, 10.65, 10.0]), 1.0, fast=None).tolist() == [10, 10, 11, 10]


def test_hold_coarser_while_moving_fast():
    v = np.arange(0, 40, 2.6)  # 2.6 steps a tick = 10.4 a second
    shown = hold(v, 1.0, rate=4.0)
    assert (np.asarray(shown[4:]) % 2 == 0).all()


def test_held_changes_at_most_four_times_a_second():
    h = Held(lambda ts: 100 * ts, 5.0, 1.0)
    ts = np.arange(0, 5, 1 / 60)
    shown = np.array([h.at(t) for t in ts])
    changes = ts[1:][np.diff(shown) != 0]
    assert len(changes) <= 4 * 5 + 1
    assert np.all(np.diff(changes) >= 0.25 - 1e-9)
    # look-ahead half a tick: at 1.0 s the shown value is the one at 1.125 s
    assert h.at(1.0) == pytest.approx(112, abs=2)


def test_counter_floors_to_tenths():
    assert counter(0.29999) == pytest.approx(0.2)
    assert counter(0.3) == pytest.approx(0.3)
    assert counter(0.99) == pytest.approx(0.9)


def test_signed_and_units():
    assert signed(3.0) == "+3"
    assert signed(-3.0) == MINUS + "3"
    assert signed(0.0) == "0"
    assert signed(math.nan) == "--"
    u = units("aviation", "m")
    assert u.speed == (KT_MS, "KT")
    assert units("metric", "m").speed[1] == "M/S"
    assert units("metric", "m", "km/h").speed[1] == "KM/H"


def test_whole_writes_a_true_minus():
    """Whole readouts (speed, height, off angle, range) carry the same true
    minus as decimal and signed ones, never as a minus zero."""
    assert whole(-12.0) == MINUS + "12"
    assert whole(-11.6) == MINUS + "12"
    assert whole(12.4) == "12"
    assert whole(-0.3) == "0"
    assert whole(-0.5) == "0"  # rounds half to even, to zero
    assert whole(0.0) == "0"
    assert whole(math.nan) == "--"
    assert "-" not in whole(-250.0)


def test_widest_reserves_a_minus_only_when_one_shows():
    """The template carries a minus exactly when some shown text does, for
    any number of decimals, and every shown text fits in it."""
    assert _widest([np.array([-12.0, 250.0])], 0) == MINUS + "000"
    assert _widest([np.array([-0.3, 50.0])], 0) == "00"  # -0.3 shows as 0
    assert _widest([np.array([-0.04, 5.0])], 1) == "0.0"
    assert _widest([np.array([-0.06, 5.0])], 1) == MINUS + "0.0"
    assert _widest([np.array([-0.004, 1.0])], 2) == "0.00"
    assert _widest([np.array([-0.006, 1.0])], 2) == MINUS + "0.00"
    cases = [
        ([-12.0, 250.0], 0), ([-0.3, 50.0], 0), ([-0.6, 5.0], 0), ([-0.5, 3.0], 0),
        ([-0.04, 5.0], 1), ([-0.06, 5.0], 1), ([-2.5, 0.3], 1), ([-0.004, 1.0], 2),
    ]  # fmt: skip
    for values, digits in cases:
        template = _widest([np.array(values)], digits)
        shown = [whole(v) if digits == 0 else decimal(v, digits) for v in values]
        assert template.startswith(MINUS) == any(s.startswith(MINUS) for s in shown)
        assert all(len(s) <= len(template) for s in shown)


# --- scoring states ---------------------------------------------------------------------


def test_states_and_bar_colours():
    # scoring: green; being scored on: amber; both: split, green on top
    s = craft_state(True, False, False, False, 0.4, 0.0)
    assert bar_colors(s, BLUE) == [GREEN]
    other = craft_state(False, False, True, False, 0.0, 0.4)
    assert other.scored_on and bar_colors(other, BLUE) == [AMBER]
    both = craft_state(True, False, True, False, 0.4, 0.2)
    assert bar_colors(both, BLUE) == [GREEN, AMBER]
    idle = craft_state(False, False, False, False, 0.3, 0.2)
    assert bar_colors(idle, BLUE) == [BLUE]
    assert bar_colors(None, BLUE) == [BLUE]
    # after a win the colours stop, the marker (in_zone) stays while the zone holds
    won = craft_state(True, True, False, False, 1.0, 0.2)
    assert won.won and not won.scoring and won.in_zone
    assert bar_colors(won, BLUE) == [BLUE]
    loser = craft_state(False, False, True, True, 0.2, 1.0)
    assert not loser.scored_on and bar_colors(loser, BLUE) == [BLUE]


def test_hit_row_follows_the_opponent_scoring():
    """Time against an aircraft is the opponent's scoring time: shown while
    above zero, amber (state.scored_on) only while it grows."""
    from flight_replay.scene.overlay.state import Readouts

    m = chase_measures()
    r = Readouts(m, units("aviation", "m"))
    s = r.state(1, 0.5)  # A scores on B
    assert s.scored_on and s.against == pytest.approx(0.5) and s.score == 0.0
    later = r.state(1, 3.0)  # A has won: B's OPP stays, no longer amber
    assert not later.scored_on and later.against >= 1.0
    assert r.state(0, 3.0).won


# --- the synthetic pursuit game for placement and drawing ----------------------------------------


def pursuit_scene(
    config: OverlayConfig | None = None,
    size=(960, 540),
    seconds=10.0,
    shots=None,
    tempo=None,
    third: bool = False,
):
    """Two aircraft on crossing circles under a fit camera (or ``shots``:
    ``Shot``s; a shot without blend is a cut), and their overlay (no
    renderer: the projector works from the tracks alone)."""
    pytest.importorskip("trimesh")
    from flight_replay.scene.camera import Director, Fit, Tracks
    from flight_replay.scene.model import placeholder_model
    from flight_replay.scene.overlay import Member, Overlay
    from flight_replay.scene.renderer import Aircraft
    from flight_replay.scene.screen import Projector
    from tests.test_scene_reference import circling_flight

    model = placeholder_model(2.0)
    flights = [
        circling_flight(radius=60.0, climb=0.0, alt=100.0, duration=seconds + 1),
        circling_flight(radius=60.0, climb=0.0, alt=104.0, heading0=180.0, turn=-1,
                        centre_ne=(0.0, 70.0), duration=seconds + 1),
    ]  # fmt: skip
    names, keys, colors = "AB", ["101", "102"], ["#0072B2", "#D55E00"]
    if third:  # a third aircraft, wide of the two
        flights.append(circling_flight(radius=40.0, climb=0.0, alt=120.0, centre_ne=(-90.0, 0.0),
                                       duration=seconds + 1))  # fmt: skip
        names, keys, colors = "ABC", [*keys, "103"], [*colors, "#009E73"]
    aircraft = [
        Aircraft(f, model, name=n, key=k, color=c, scale=4.0, trail_s=4.0)
        for f, n, k, c in zip(flights, names, keys, colors, strict=True)
    ]
    origin = (0.0, 0.0, 0.0)
    tracks = Tracks([ac.subject(origin, str(i)) for i, ac in enumerate(aircraft)],
                    size[0] / size[1])  # fmt: skip
    if shots is None:
        director = Director.single(Fit(bearing=200.0, elevation=60.0, margin=0.45))
    else:
        director = Director(shots)
    cuts = [s.start for s in director.shots[1:] if s.blend <= 0]
    projector = Projector(aircraft, origin, size, lambda t: director.view(t, tracks), tracks.keys)
    members = [Member(a.key, a.name, f"pilot {a.name}", a.color, a.trail_s) for a in aircraft]
    config = config or OverlayConfig.model_validate(
        {"title": {"text": "Synthetic pursuit game", "subtitle": "two circles"}}
    )
    return aircraft, Overlay(config, members, projector, flights, seconds, cuts, tempo)


def directed_shots():
    """Cuts and blends between camera modes over the synthetic pursuit game: a side
    view, a cut to a chase of A (B leaves and re-enters the frame), a blend
    to a top view through the close pass, a cut to a chase of B, a blend back to
    a side view."""
    from flight_replay.scene.camera import Chase, Fit, Shot, Top

    return [
        Shot(0.0, Fit(bearing=200.0, elevation=25.0, margin=0.25)),
        Shot(2.0, Chase(target="101", range=22.0, elevation=15.0, bearing=-40.0, fov=55.0)),
        Shot(4.0, Top(margin=0.3), blend=1.5),
        Shot(6.3, Chase(target="102", range=25.0, elevation=12.0, fov=50.0)),
        Shot(8.0, Fit(bearing=100.0, elevation=20.0, margin=0.3), blend=1.5),
    ]


def placement_faults(ov, times) -> list[tuple[float, object, str]]:
    """Every fault of the overlay's placement at ``times``, as drawn: a label
    or the readout outside the safe area, over the title or clock, over
    another label or the readout, over an aircraft or a marker square;
    a label at rest over the line of sight (moving, it may cross it)."""
    from flight_replay.scene.overlay.placement import (
        los_segment,
        outside,
        points_in,
        rect_overlap_area,
        segment_in_boxes,
    )

    plan = ov.plan()
    out = []
    for t in times:
        t = float(t)
        on, labels, rbox = _boxes_at(ov, t)
        boxes = {i: np.array(b[0]) for i, b in labels.items()}
        if rbox is not None:
            boxes["readout"] = np.array(rbox)
        squares = [np.array(q) for q in ov.squares(t, on)]
        seg = los_segment(on[0], on[1], ov.config.label.gap)
        for k, box in boxes.items():
            if outside(box, ov.safe) > 1e-6:
                out.append((t, k, "outside the safe area"))
            if any(rect_overlap_area(box, np.array(r)) > 0 for r in ov.keepouts):
                out.append((t, k, "over the title or clock"))
            for k2, other in boxes.items():
                if k2 != k and rect_overlap_area(box, other) > 0:
                    out.append((t, k, f"over {k2}"))
            for a in on:
                if a.visible and points_in(a.points, box[None])[0] > 0:
                    out.append((t, k, f"over aircraft {a.key}"))
            if any(rect_overlap_area(box, q) > 0 for q in squares):
                out.append((t, k, "over a marker square"))
            at_rest = k != "readout" and not _moving(plan.labels[k], t)
            if (seg is not None and at_rest and segment_in_boxes(seg[0], seg[1], box) > 0
                    and not (_at_edge(ov, on[k]) and _sliding(ov, k, t))):  # fmt: skip
                out.append((t, k, "on the line of sight at rest"))
    return out


@pytest.fixture(scope="module")
def game():
    return pursuit_scene()


def _boxes_at(ov, t):
    from flight_replay.scene.overlay.layer import scaled

    on = [scaled(o, 1 / ov.u) for o in ov.projector.at(t)]
    labels, rbox = ov.placed(t, on)
    return on, labels, rbox


def _moving(track, t: float) -> bool:
    """Whether a planned element is on its way between two places at ``t``."""
    return bool(track.evaluate([t])[1][0])


def _at_edge(ov, aircraft) -> bool:
    """Whether the aircraft's reference point is outside the frame, so its
    label is held at the frame's edge (``offscreen = "edge"``)."""
    x, y = aircraft.xy
    x0, y0, x1, y1 = ov.frame
    return not (x0 <= x <= x1 and y0 <= y <= y1)


def _sliding(ov, k, t: float, step: float = 1 / 240) -> bool:
    """Whether label ``k`` moves on the screen at ``t`` though its plan holds
    its place. Only asked of a label held at the frame's edge: it slides
    along the edge with its aircraft coming in from outside (carried, not at
    rest), which the plan does not see as a move."""
    a = _boxes_at(ov, max(t - step, 0.0))[1].get(k)
    b = _boxes_at(ov, min(t + step, ov.duration))[1].get(k)
    return a is not None and b is not None and np.abs(np.subtract(a[0], b[0])).max() > 1.0


def test_placement_keeps_clear(game):
    """At every 1/30 s and every 1/120 s: no label or readout over an
    aircraft, a marker square, another label or the readout, the title
    or clock, or outside the safe area; no label at rest over the line of
    sight. A label on its way round its aircraft may pass over the line of
    sight: it must cross it to get from one side of it to the other."""
    _, ov = game
    assert placement_faults(ov, np.arange(0.0, 10.0, 1 / 30)) == []
    assert placement_faults(ov, np.arange(0.0, 10.0, 1 / 120)) == []


SCORING_ZONE = {"max_range": 150.0, "half_angle": 12.0}  # A scores on B from about 6.4 s


@pytest.mark.parametrize("offscreen", ["edge", "hide"])
def test_placement_keeps_clear_through_cuts_and_blends(offscreen):
    """The same at every frame (and every 1/120 s) of a clip with cuts and
    blends between camera modes, an aircraft leaving the frame and the
    marker square, including the first frame after each cut and every
    frame of every move. With the callsign in the tag, the size the
    placement's costs were set on: with the narrow tab alone (the default
    with the strip) one tag of this game rests on the line of sight for a
    tenth of a second near 9.2 s (ROADMAP, the data blocks' drawn path)."""
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic pursuit game", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "label": {"offscreen": offscreen, "callsign": True}}
    )  # fmt: skip
    _, ov = pursuit_scene(config, shots=directed_shots())
    plan = ov.plan()
    assert sum(np.count_nonzero(np.diff(t.states)) for t in plan.labels.values()) > 0
    times = np.unique(np.concatenate([np.arange(0.0, 10.0, 1 / 120), ov.cuts]))
    assert placement_faults(ov, times) == []


def leader_faults(ov, times) -> list[tuple[float, object, str]]:
    """Every fault of the leaders as drawn at ``times``: a leader that does
    not end on its own block's border, runs through its own block (its
    plate or text) or through another block or the readout, starts inside
    a marker square or passes through one."""
    from flight_replay.scene.overlay.placement import clip_line

    def through(p, q, rect, inset: float) -> bool:
        r = (rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset)
        part = clip_line(p, q, r)
        return part is not None and float(np.linalg.norm(part[1] - part[0])) > 1e-6

    out = []
    for t in times:
        t = float(t)
        on, labels, rbox = _boxes_at(ov, t)
        squares = ov.squares(t, on)
        for i, (box, start, end, _) in labels.items():
            start, end = np.asarray(start), np.asarray(end)
            near = np.clip(end, box[:2], box[2:])
            if np.hypot(*(end - near)) > 1e-6 or (
                min(end[0] - box[0], box[2] - end[0], end[1] - box[1], box[3] - end[1]) > 1e-6
            ):
                out.append((t, i, "leader does not end on its block's border"))
            if through(start, end, box, 1e-3):
                out.append((t, i, "leader through its own block"))
            others = [b for k, (b, *_) in labels.items() if k != i]
            if rbox is not None:
                others.append(rbox)
            if any(through(start, end, b, 0.0) for b in others):
                out.append((t, i, "leader through another block"))
            for q in squares:
                inner = (q[0] + 0.5, q[1] + 0.5, q[2] - 0.5, q[3] - 0.5)
                if np.all(start > inner[:2]) and np.all(start < inner[2:]):
                    out.append((t, i, "leader starts inside a marker square"))
                elif through(start, end, q, 0.5):
                    out.append((t, i, "leader through a marker square"))
    return out


@pytest.mark.parametrize(
    "style,offscreen",
    [("block", "edge"), ("block", "hide"), ("outline", "edge"), ("chip", "edge")],
)
def test_leaders_keep_off_the_blocks_through_cuts_and_blends(style, offscreen):
    """At every frame (30 fps, and the first frame after each cut) of a clip
    with cuts and blends, an aircraft leaving the frame (its label pinned to
    the frame's edge) and marker squares: each leader ends on its own
    block's border and runs through no block, its own included, and stops
    at the border of a marker square round its aircraft."""
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic pursuit game", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "label": {"style": style, "offscreen": offscreen}}
    )  # fmt: skip
    _, ov = pursuit_scene(config, shots=directed_shots())
    times = np.unique(np.concatenate([np.arange(0.0, 10.0, 1 / 30), ov.cuts]))
    assert leader_faults(ov, times) == []


def test_leader_attaches_at_the_nearest_point_of_its_block():
    """The leader runs along the line from the aircraft (or, off screen,
    the frame's edge) to the nearest point of the block, from just outside
    the drawn aircraft, or from the border of a square round it."""
    from flight_replay.scene.overlay.placement import leader

    pts = np.array([[-10.0, -5.0], [10.0, 5.0], [0.0, 8.0]])
    xy = np.zeros(2)
    box = np.array([40.0, 30.0, 140.0, 90.0])  # below right: the top-left corner is nearest
    start, end = leader(xy, pts, box, gap=8.0)
    assert np.allclose(end, [40.0, 30.0])
    d = end / np.linalg.norm(end)
    assert np.allclose(start, d * (max(pts @ d) + 8.0))
    box = np.array([40.0, -20.0, 140.0, 40.0])  # level with it: the near side
    assert np.allclose(leader(xy, pts, box, 8.0)[1], [40.0, 0.0])
    square = np.array([-25.0, -25.0, 25.0, 25.0])  # a marker square round the aircraft
    start, end = leader(xy, pts, box, 8.0, square)
    assert np.allclose(start, [25.0, 0.0]) and np.allclose(end, [40.0, 0.0])
    start, end = leader(xy, pts, np.array([5.0, -20.0, 140.0, 40.0]), 8.0)  # no room
    assert np.allclose(start, end)


def test_offscreen_label_at_the_frame_edge():
    """In a chase of A, B leaves the frame: with ``offscreen = "edge"`` its
    label stays inside the safe area with its leader pointing to where B
    is; with "hide" it has none."""
    from flight_replay.scene.camera import Chase, Shot

    shots = [Shot(0.0, Chase(target="101", range=22.0, elevation=15.0, fov=40.0))]
    seen = {}
    for mode in ("edge", "hide"):
        config = OverlayConfig.model_validate({"label": {"offscreen": mode}})
        _, ov = pursuit_scene(config, shots=shots)
        w, h = ov.frame[2], ov.frame[3]
        for t in np.arange(0.0, 10.0, 0.1):
            on, labels, _ = _boxes_at(ov, float(t))
            b = on[1]
            if not b.visible or (0 <= b.xy[0] <= w and 0 <= b.xy[1] <= h):
                continue
            seen[mode] = seen.get(mode, 0) + 1
            if mode == "hide":
                assert 1 not in labels
                continue
            box, start, end, _ = labels[1]
            x0, y0, x1, y1 = ov.safe
            assert x0 - 1e-6 <= box[0] and box[2] <= x1 + 1e-6, t
            assert y0 - 1e-6 <= box[1] and box[3] <= y1 + 1e-6, t
            leader = np.asarray(start) - np.asarray(end)  # from the box towards the aircraft
            towards = b.xy - np.asarray(end)
            assert leader @ towards > 0, t
    assert seen.get("edge", 0) > 3 and seen.get("hide", 0) > 3


def test_placement_never_jumps(game):
    """Between frames 1/240 s apart, a label moves (relative to its aircraft)
    by at most a few reference pixels; over the clip it moves only a few times."""
    _, ov = game
    prev = None
    worst = 0.0
    for t in np.arange(0.0, 10.0, 1 / 240):
        on, labels, rbox = _boxes_at(ov, t)
        cur = {i: np.array(b[0])[:2] - on[i].xy for i, b in labels.items()}
        if rbox is not None:
            cur["r"] = np.array(rbox)[:2] - (on[0].xy + on[1].xy) / 2
        if prev is not None:
            for k in cur.keys() & prev.keys():
                worst = max(worst, float(np.abs(cur[k] - prev[k]).max()))
        prev = cur
    assert worst < 12.0
    for track in ov.plan().labels.values():
        assert np.count_nonzero(np.diff(track.states)) <= 8


def test_frame_depends_on_its_time_alone():
    """The overlay over a frame at time T is the same whether it is the only
    frame drawn or one of a clip's frames drawn in order (no state)."""
    _, ov_clip = pursuit_scene()
    _, ov_one = pursuit_scene()
    from flight_replay.scene.clip import frame_times

    times = frame_times(0.0, 6.0, 10, 1.0)
    blank = np.zeros((540, 960, 4), np.uint8)
    blank[..., 3] = 255
    clip = [ov_clip.draw(blank.copy(), float(t)) for t in times]
    for k in (53, 21, 0):
        assert np.array_equal(ov_one.draw(blank.copy(), float(times[k])), clip[k])


def test_overlay_options_switch_elements_off():
    config = OverlayConfig.model_validate(
        {
            "title": {"show": False},
            "clock": {"show": False},
            "label": {"show": False},
            "line_of_sight": {"show": False},
            "marker": {"show": False},
            "trail": {"style": "none"},
            "strip": {"show": False},
        }
    )
    _, ov = pursuit_scene(config)
    blank = np.zeros((540, 960, 4), np.uint8)
    blank[..., 3] = 255
    assert np.array_equal(ov.draw(blank.copy(), 3.0), blank)


def test_label_rows_and_hit_option():
    """The block's state row (SCORE, OPP) adds height only while there is
    something to show, and ``opponent = false`` drops OPP."""
    from flight_replay.scene.overlay.elements import Content

    _, ov = pursuit_scene(OverlayConfig.model_validate({"label": {"style": "block"}}))
    lab = ov.label
    plain = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.0, 0.0))
    other = Content("A", "", BLUE, {}, craft_state(False, False, True, False, 0.0, 0.3))
    assert lab.spec(other).height > lab.spec(plain).height
    assert lab.spec(other).anchor_y == lab.spec(plain).anchor_y  # it grows downwards
    cfg = OverlayConfig.model_validate({"label": {"style": "block", "opponent": False}})
    _, ov2 = pursuit_scene(cfg)
    assert ov2.label.spec(other).height == ov2.label.spec(plain).height


def test_bar_keeps_the_identity_colour_unless_asked_for_the_state():
    """``bar = "identity"`` (default): the bar is the aircraft's colour while
    it is scored on; ``bar = "state"``: amber then, as in 0.5."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content
    from flight_replay.scene.overlay.state import AMBER

    other = Content(
        "A", "", BLUE, {"speed": "30"}, craft_state(False, False, True, False, 0.0, 0.3)
    )

    def bar_pixel(option):
        label = {"style": "block", **({"bar": option} if option else {})}
        cfg = OverlayConfig.model_validate({"label": label, "plate": "flat"})
        ov = pursuit_scene(cfg)[1]
        lab = ov.label
        frame = np.zeros((300, 400, 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        lab.draw(pen, 1.0, (100, 50, 300, 250), True, (90, 150), (100, 150), other)
        pen.flush()
        return tuple(int(v) for v in frame[150, 102, :3])

    assert bar_pixel(None) == bar_pixel("identity") == BLUE[:3]
    assert bar_pixel("state") == AMBER[:3]


def test_label_role_and_leader_options_do_what_they_say():
    from dataclasses import replace

    from pydantic import ValidationError

    _, ov = pursuit_scene(OverlayConfig.model_validate({"label": {"role": "name"}}))
    ov.members = [replace(m, name="Glider") for m in ov.members]
    assert ov.content(0, 1.0).role == "Glider"  # the file's Name, not the callsign again
    _, ov = pursuit_scene(OverlayConfig.model_validate({"label": {"role": "pilot"}}))
    assert ov.content(0, 1.0).role == "pilot A"
    chip = pursuit_scene(OverlayConfig.model_validate({"label": {"style": "chip"}}))[1]
    assert chip.lengths == (50.0,)  # the chip's own leader by default
    cfg = {"label": {"style": "chip", "leaders": [90, 30]}}
    assert pursuit_scene(OverlayConfig.model_validate(cfg))[1].lengths == (30.0, 90.0)
    assert pursuit_scene()[1].lengths == (70.0, 110.0, 150.0)
    with pytest.raises(ValidationError, match=r"strip\.second"):
        OverlayConfig.model_validate({"strip": {"second": "imperial"}})


def test_clock_text():
    from flight_replay.scene.overlay.elements import Clock
    from flight_replay.scene.overlay.look import clock_look

    c = Clock(clock_look("shadow", "BarlowSemiCondensed-Medium.ttf"), 30.0, 1)
    assert c.text(7.56) == "00:07.5"
    assert c.text(75.0) == "01:15.0"
    assert Clock(c.look, 30.0, 0).text(9.99) == "00:09"


def test_config_errors_name_the_key():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="max_range"):
        OverlayConfig.model_validate({"scoring": {"min_range": 50, "max_range": 40}})
    with pytest.raises(ValidationError, match="pair"):
        OverlayConfig.model_validate({"pair": ["101", "101"]})
    with pytest.raises(ValidationError, match="style"):
        OverlayConfig.model_validate({"label": {"style": "fancy"}})


def test_every_overlay_option_is_listed_with_help():
    from flight_replay.scene.overlay.config import describe_overlay

    items = describe_overlay()
    tables = {i["table"] for i in items}
    assert {"overlay", "overlay.title", "overlay.clock", "overlay.label", "overlay.trail",
            "overlay.scoring", "overlay.placement"} <= tables  # fmt: skip
    for item in items:
        for o in item["options"]:
            assert o["help"], f"{item['table']}.{o['name']} has no help"


def test_cli_lists_overlay_options():
    from typer.testing import CliRunner

    from flight_replay.cli import app

    out = CliRunner().invoke(app, ["scene", "overlay"])
    assert out.exit_code == 0
    assert "[overlay.label]" in out.output and "opponent = true" in out.output


def test_chinese_title_draws():
    """A title in Chinese is drawn with the bundled Noto Sans TC subset."""
    from flight_replay.hud.typeset import Face

    face = Face("BarlowSemiCondensed-Medium.ttf", 30.0)
    runs, width = face.runs("追逐 game 2")
    assert width > 0 and len(runs) >= 2
    assert all(len(r.glyphs) and min(r.glyphs) > 0 for r in runs)  # no missing glyphs


def test_viterbi_moves_freely_at_a_cut():
    """At a cut (a shot change without a blend) any place may follow any
    other at no cost; elsewhere a move costs the switch."""
    from flight_replay.scene.overlay.placement import viterbi

    costs = np.array([[0.0, 5.0, 9.0], [0.0, 5.0, 9.0], [9.0, 9.0, 0.0], [9.0, 9.0, 0.0]])
    stay = viterbi(costs, 100.0, np.zeros(4, bool))
    assert list(stay) == [0, 0, 0, 0]
    free = np.array([False, False, True, False])
    assert list(viterbi(costs, 100.0, free)) == [0, 0, 2, 2]


# --- calm blocks: the drawn path, cuts, the options as in 0.4 ---------------------------


def _grid(n: int = 41, cell: float = 10.0):
    """A square grid of offsets from -cell * (n // 2) to cell * (n // 2)."""
    from flight_replay.scene.overlay.placement import OffsetGrid

    half = cell * (n // 2)
    return OffsetGrid(-half, -half, cell, n, n)


def test_glide_goes_round_an_obstacle_in_time_and_no_faster_than_a_cell():
    """A box held at offset (0, 0) whose place is covered from step 20 to 40
    leaves before it is covered, at most one cell per step (straight or
    diagonal), is never covered, and comes back afterwards."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 60
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    block = (480.0, 480.0, 620.0, 560.0)  # over the box at offset (0, 0) and round it

    def costs(k):
        rects = [block] if 20 <= k < 40 else []
        return glide_costs(grid, ref, size, np.zeros(2), [], rects, safe)

    path, fresh = glide(grid, costs, n, np.zeros(n, bool), [None] * n)
    assert fresh[0] and not fresh[1:].any()
    steps = np.abs(np.diff(path, axis=0)).max(axis=1)
    assert steps.max() <= grid.cell + 1e-9
    for k in range(20, 40):
        x, y = ref + path[k]
        assert x + size[0] <= block[0] or x >= block[2] or y + size[1] <= block[1] or y >= block[3]
    assert np.allclose(path[:5], 0.0) and np.allclose(path[-5:], 0.0)
    assert np.abs(path[19]).max() > 0  # on its way before the obstacle comes


def test_glide_keeps_off_aircraft_and_the_line_of_sight():
    """Aircraft outline points and points along the line of sight under the
    planned place push the box off them."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 30
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    craft = [np.array([[550.0, 520.0], [560.0, 515.0]])]
    line = np.stack([np.linspace(400, 700, 60), np.full(60, 530.0)], -1)
    for points, ln in ((craft, None), ([], line)):

        def costs(k, p=points, ln=ln):
            return glide_costs(grid, ref, size, np.zeros(2), p, [], safe, ln)

        path, _ = glide(grid, costs, n, np.zeros(n, bool), [None] * n)
        x0, y0 = ref + path[n // 2]
        pts = points[0] if points else ln
        inside = (pts[:, 0] > x0) & (pts[:, 0] < x0 + size[0]) & (pts[:, 1] > y0)
        assert not (inside & (pts[:, 1] < y0 + size[1])).any()


def test_glide_holds_across_a_cut_or_begins_afresh():
    """At a cut, a block whose screen position after the cut (the hold shift)
    is clear keeps it and glides on from there; where it would be covered
    there, it is not drawn there: it begins afresh or, having made room
    before the cut, keeps a screen position that is clear. Without a hold it
    begins afresh at its place."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 40
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    start = np.zeros(n, bool)
    start[20] = True
    hold = [None] * n
    hold[20] = (0, 5)  # the block stays on the screen: its offset grows by five cells

    def costs_with(rects_after):
        return lambda k: glide_costs(grid, ref, size, np.zeros(2), [],
                                     rects_after if k >= 20 else [], safe)  # fmt: skip

    held, fresh = glide(grid, costs_with([]), n, start, hold)
    assert np.allclose(held[20], held[19] + [50.0, 0.0]) and not fresh[20]
    assert np.abs(np.diff(held[20:], axis=0)).max() <= grid.cell + 1e-9
    assert np.allclose(held[-1], 0.0)  # back at its place in the end
    covered, fresh = glide(grid, costs_with([(612.0, 480.0, 700.0, 560.0)]), n, start, hold)
    x = ref[0] + covered[20, 0]
    assert x + size[0] <= 612.0  # not where it would have been held
    assert fresh[20] or np.allclose(covered[20], covered[19] + [50.0, 0.0])
    jumped, fresh = glide(grid, costs_with([]), n, start, [None] * n)
    assert fresh[20] and np.allclose(jumped[20], 0.0)


def test_smooth_runs_never_crosses_a_fresh_beginning():
    from flight_replay.scene.overlay.placement import smooth_runs

    path = np.zeros((30, 2))
    path[15:] = 100.0
    path[10] = np.nan
    fresh = np.zeros(30, bool)
    fresh[15] = True
    out = smooth_runs(path, fresh, 2.0)
    assert np.allclose(out[:10], 0.0) and np.isnan(out[10]).all()
    assert np.allclose(out[15:], 100.0)
    step = np.zeros((30, 2))
    step[20:] = 30.0
    smoothed = smooth_runs(step, np.zeros(30, bool), 2.0)
    assert np.abs(np.diff(smoothed, axis=0)).max() < 10.0  # eased, not a step


def test_drawn_offset_and_fade_at_a_cut():
    """The drawn offset is linear between steps but never across a cut; a
    block fading at a cut is clear at the cut and opaque a fade away."""
    from flight_replay.scene.overlay.placement import Drawn

    times = np.array([0.0, 0.1, 0.2, 0.3])
    after = np.array([False, False, True, False])
    off = np.array([[0.0, 0.0], [10.0, 0.0], [50.0, 0.0], [60.0, 0.0]])
    d = Drawn(times, after, {0: off}, {0: [0.2]}, 0.1)
    assert np.allclose(d.offset(0, 0.05), [5.0, 0.0])
    assert np.allclose(d.offset(0, 0.15), [10.0, 0.0])  # held, not drawn towards the next shot
    assert np.allclose(d.offset(0, 0.25), [55.0, 0.0])
    assert d.offset(1, 0.1) is None
    assert d.alpha(0, 0.2) == pytest.approx(0.0)
    assert d.alpha(0, 0.05) == 1.0 and d.alpha(0, 0.35) == 1.0
    assert 0.0 < d.alpha(0, 0.15) < 1.0 and 0.0 < d.alpha(0, 0.25) < 1.0


def _directed(placement: dict | None = None, look: dict | None = None):
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic pursuit game", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "placement": {"cache": False, **(placement or {})},
         # the tag with its callsign and the units the placement's tests were written on
         "units": "aviation",
         **(look or {"label": {"callsign": True}, "strip": {"rows": list(LABEL_ROWS)}})}
    )  # fmt: skip
    return pursuit_scene(config, shots=directed_shots())[1]


AS_IN_0_4 = {"correction": "shortest", "cut": "jump", "max_speed": 0, "switch_cost": 150,
             "dwell": 0.2}  # fmt: skip
LOOK_0_4 = {"label": {"style": "block"}, "strip": {"show": False}, "range_unit": "m",
            "case": "caps"}  # fmt: skip


def test_drawn_path_keeps_to_max_speed_between_cuts():
    """Between steps of the drawn path (1/30 s of video) a block's offset from
    where it hangs changes by about max_speed / 30 at most (the smoothing and
    the exact hold at a cut add a little), but at a cut."""
    ov = _directed()
    d = ov.plan().drawn
    limit = ov.config.placement.max_speed * (d.times[1] - d.times[0]) / ov.tempo.speed
    for off in d.offsets.values():
        step = np.hypot(*np.diff(off, axis=0).T)
        ok = np.isfinite(step) & ~d.after_cut[1:]
        assert step[ok].max() <= 1.1 * limit


def test_cut_options_fade_hold_and_jump():
    """jump: nothing fades; fade: every block drawn on both sides of a cut
    fades there; hold: some block keeps its screen position across a cut,
    and only the blocks that do not hold fade."""
    from flight_replay.scene.overlay.layer import scaled

    def at(ov, t):
        on = [scaled(o, 1 / ov.u) for o in ov.projector.at(t)]
        labels, rbox = ov.placed(t, on)
        out = {i: np.array(b[0]) for i, b in labels.items()}
        if rbox is not None:
            out["readout"] = np.array(rbox)
        return out

    jump, fade, hold = (_directed({"cut": c}) for c in ("jump", "fade", "hold"))
    assert all(not f for f in jump.plan().drawn.fades.values())
    cut = 6.3
    both = at(fade, cut - 1e-3).keys() & at(fade, cut).keys()
    assert both and all(cut in fade.plan().drawn.fades[k] for k in both)
    before, after = at(hold, cut - 1e-3), at(hold, cut)
    kept = [k for k in before.keys() & after.keys()
            if np.abs(before[k] - after[k]).max() < 8.0]  # fmt: skip
    assert kept
    assert all(cut not in hold.plan().drawn.fades[k] for k in kept)
    assert hold.alphas(cut, kept) == {}


def test_options_as_in_0_4_plan_as_0_4_did():
    """With the options of 0.4 the plan is the one plan's own defaults give
    and nothing is worked out ahead for drawing (each frame is settled on
    its own)."""
    from flight_replay.scene.overlay.placement import plan

    ov = _directed(AS_IN_0_4)
    g = ov.geometry()
    dwell, ease = ov._plan_times()
    old = plan(g, dwell, ease, ov.cuts)
    new = ov.plan()
    assert new.drawn is None
    for i, track in old.labels.items():
        assert np.array_equal(track.states, new.labels[i].states)
        assert new.labels[i].move_s is None or not np.isfinite(new.labels[i].move_s).any()


def test_options_as_in_0_4_place_the_blocks_where_0_4_1_did(monkeypatch):
    """With the options of 0.4 the blocks are where release 0.4.1 put them
    (frozen in tests/reference/overlay/placement-0.4.1.npz, made with the
    0.4.1 code from the same synthetic pursuit game). The block's size is held to
    0.4.1's: its callsign has grown since, and its words were others."""
    import dataclasses
    from pathlib import Path

    from flight_replay.scene.overlay import look
    from flight_replay.scene.overlay.layer import scaled

    monkeypatch.setitem(look.BLOCK_LOOKS, "block", dataclasses.replace(look.BLOCK, head_cap=24.0))
    old = {"SCORE_WORD": "AIM", "OPP_WORD": "HIT", "ANGLE_WORD": "ATA"}  # the words of 0.4.1
    for name, word in old.items():
        monkeypatch.setattr(look, name, word)
    ref = np.load(Path(__file__).parent / "reference" / "overlay" / "placement-0.4.1.npz")
    ov = _directed(AS_IN_0_4, LOOK_0_4)
    for k, p in enumerate(ref["paces"]):
        on = [scaled(o, 1 / ov.u) for o in ov.projector.at(float(p))]
        labels, rbox = ov.placed(float(p), on)
        for i in (0, 1):
            want = ref[f"label{i}"][k]
            if np.isnan(want).all():
                assert i not in labels, (p, i)
            else:
                assert np.allclose(labels[i][0], want, atol=1e-6), (p, i)
        if np.isnan(ref["readout"][k]).all():
            assert rbox is None, p
        else:
            assert np.allclose(rbox, ref["readout"][k], atol=1e-6), p


def test_placement_option_pairs_are_checked():
    with pytest.raises(ValueError, match="needs cut"):
        OverlayConfig.model_validate({"placement": {"correction": "shortest", "cut": "hold"}})
    with pytest.raises(ValueError, match="max_speed"):
        OverlayConfig.model_validate({"placement": {"max_speed": 0}})
    OverlayConfig.model_validate({"placement": AS_IN_0_4})


def test_a_fading_block_is_drawn_as_one_translucent_group():
    """Pen.opacity lays what is flushed inside over the canvas at that
    opacity, outline and colour together."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.hud.style import Style, StyleConfig

    def drawn(alpha):
        frame = np.zeros((20, 20, 4), np.uint8)
        surface = skia.Surface(frame)
        pen = Pen(surface.getCanvas(), Style.resolve(StyleConfig(), 360))
        with pen.opacity(alpha):
            pen.fill_rect((4, 4, 16, 16), (255, 255, 255, 255))
            pen.flush()
        return frame

    full, half, none = drawn(1.0), drawn(0.5), drawn(0.0)
    assert full[10, 10, 3] == 255 and abs(int(half[10, 10, 3]) - 128) <= 1
    assert not none.any()


def test_what_a_fading_block_hides_fades_back_in():
    """Trails are cut round a block's plate; while the block fades at a cut
    they show through as much as the block is gone, not as a hole."""
    import skia

    ov = _directed({"cut": "fade"})
    pace = next(float(t) for t in np.arange(0.5, ov.pace_duration, 0.1)
                if ov.prepare(float(t)).trails)  # fmt: skip
    marks = ov.prepare(pace).trails
    w, h = ov.size
    pts = np.concatenate([m[2] for m in marks])
    pts = pts[np.isfinite(pts).all(axis=1)]
    x, y = pts[len(pts) // 2]
    r = (x - 40, y - 40, x + 40, y + 40)  # a plate over the middle of a trail

    def inside(plates):
        frame = np.zeros((h, w, 4), np.uint8)
        canvas = skia.Surface(frame).getCanvas()
        ov._trails(canvas, ov.tempo.flight(pace), marks, None, plates)
        x0, y0, x1, y1 = (round(float(v)) for v in r)
        return float(frame[y0:y1, x0:x1, 3].sum())

    free, opaque, half = inside([]), inside([(r, 1.0)]), inside([(r, 0.5)])
    assert free > 0 and opaque < 0.05 * free
    assert 0.3 * free < half < 0.7 * free


def test_plan_key_reads_the_aircraft_between_the_plan_steps():
    """The drawn path samples the aircraft every 1/30 s of video, finer than
    the plan; a change there alone must give another key."""
    ov = _directed()
    g = ov.geometry()
    key = ov.plan_key(g)
    assert ov.plan_key(g) == key
    times, after_cut, flight, xy, pts, radius = ov._fine()
    xy = xy.copy()
    xy[0, 1] += 0.5  # between two steps of the plan, one aircraft a little elsewhere
    ov._fine_cache = (times, after_cut, flight, xy, pts, radius)
    assert ov.plan_key(g) != key


# --- the tag and the bottom strip (chosen 2026-12-13) ----------------------------------


def test_a_pursuit_game_has_tags_and_the_strip_by_default():
    """A pursuit game: tags with SCORE only, the values in the strip, range and closing speed
    in its middle (so not on the line), and the blocks keep off the strip."""
    from flight_replay.scene.overlay.elements import BlockLabel, TagLabel

    _, ov = pursuit_scene()
    assert isinstance(ov.label, TagLabel)
    assert ov.strip is not None and ov.strip.centre is not None
    assert not ov._has_readout()

    def kept_off(box):
        return any(k[0] <= box[0] and k[1] <= box[1] and k[2] >= box[2] and k[3] >= box[3]
                   for k in ov.keepouts)  # fmt: skip

    # the default: one bar in the middle of the safe area, the three groups side by side
    left, centre, right = ov.strip.boxes(ov.safe)
    bar = ov.strip.bar(ov.safe)
    mid = (ov.safe[0] + ov.safe[2]) / 2
    assert left[2] < centre[0] < centre[2] < right[0] and left[3] == ov.safe[3]
    assert bar[0] < left[0] and right[2] < bar[2]
    assert (bar[0] + bar[2]) / 2 == pytest.approx(mid) and ov.safe[0] < bar[0]
    assert right[0] - centre[2] == pytest.approx(centre[0] - left[2])
    assert kept_off(bar)
    # layout = "panels": a plate per aircraft at the sides of the safe area
    ov = pursuit_scene(OverlayConfig.model_validate({"strip": {"layout": "panels"}}))[1]
    left, centre, right = ov.strip.boxes(ov.safe)
    assert left[0] == ov.safe[0] and right[2] == ov.safe[2] and left[3] == ov.safe[3]
    assert left[2] < centre[0] < centre[2] < right[0]
    assert ov.strip.bar(ov.safe) == (left[0], left[1], right[2], right[3])
    for box in (left, centre, right):
        assert kept_off(box)
    off = pursuit_scene(OverlayConfig.model_validate({"strip": {"show": False}}))[1]
    assert off.strip is None and isinstance(off.label, BlockLabel) and off._has_readout()
    no_range = pursuit_scene(OverlayConfig.model_validate({"strip": {"range": False}}))[1]
    assert no_range.strip.centre is None and no_range._has_readout()
    both = {"strip": {"range": True}, "line_of_sight": {"readout": True}}
    assert pursuit_scene(OverlayConfig.model_validate(both))[1]._has_readout()


def test_strip_values_in_both_systems():
    """Aviation first, metric small under it (m/s, m), from the measured
    value, not from the rounded first one; metric first (the default) puts kt
    and ft under it; none shows one system. The range follows the first
    system."""
    default = pursuit_scene()[1]
    assert default.units.speed[1] == "m/s" and default.units.range[1] == "m"
    assert default.second.u.speed[1] == "kt" and default.strip.fields == ["speed", "height"]
    _, ov = pursuit_scene(OverlayConfig.model_validate({"units": "aviation", "case": "caps"}))
    assert ov.units.range[1] == "FT" and ov.second.u.speed[1] == "m/s"
    assert set(ov.strip.seconds) == {"speed", "height"}
    for t in (2.0, 5.0, 8.0):
        kt = float(ov.readouts.field("speed", 0, t))
        ms = float(ov.second.field("speed", 0, t))
        assert abs(ms - kt * KT_MS) <= 1.0
        ft = float(ov.readouts.field("height", 0, t))
        m = float(ov.second.field("height", 0, t))
        assert abs(m - ft * 0.3048) <= 2.0
    metric = pursuit_scene(OverlayConfig.model_validate({"units": "metric"}))[1]
    assert metric.units.range[1] == "m" and metric.second.u.speed[1] == "kt"
    # The metres under feet are the metres a metric overlay shows first, not
    # feet rounded to 5 and converted (which would land between them).
    ts = np.arange(1.0, 9.0, 0.25)
    assert all(ov.second.field("height", 0, t) == metric.readouts.field("height", 0, t)
               for t in ts)  # fmt: skip
    converted = [str(round(float(ov.readouts.field("height", 0, t)) * 0.3048)) for t in ts]
    assert converted != [ov.second.field("height", 0, t) for t in ts]
    one = pursuit_scene(OverlayConfig.model_validate({"strip": {"second": "none"}}))[1]
    assert one.second is None and one.strip.seconds == {}
    metres = pursuit_scene(OverlayConfig.model_validate({"units": "aviation", "range_unit": "m"}))[
        1
    ]
    assert metres.units.range[1] == "m"


def test_speed_in_metres_per_second():
    """speed_unit = "m/s": speed and closing speed in M/S in the strip, on the line
    and in blocks; under metric units the small value stays kt, and under
    aviation units (whose second system is metric) it is not shown twice."""
    assert units("metric", "m", "m/s").speed == (1.0, "M/S")
    assert units("aviation", "ft", "km/h").speed[1] == "KM/H"
    assert units("aviation", "ft").height[1] == "FT"
    cfg = OverlayConfig.model_validate({"units": "metric", "speed_unit": "m/s", "case": "caps"})
    ms = pursuit_scene(cfg)[1]
    kmh = pursuit_scene(OverlayConfig.model_validate({"units": "metric", "speed_unit": "km/h"}))[1]
    assert pursuit_scene()[1].units.speed[1] == "m/s"  # metric's own speed unit, lower case
    assert ms.units.speed[1] == "M/S" and ms.units.height[1] == "M"
    assert ms.second.u.speed[1] == "kt" and "speed" in ms.strip.seconds
    assert ms.strip.centre["speed_unit"] == "M/S"
    assert ms.strip.centre["closing_second"][0] == "kt"
    for t in (2.0, 5.0, 8.0):
        v_ms = float(ms.readouts.field("speed", 0, t))
        v_kmh = float(kmh.readouts.field("speed", 0, t))
        assert abs(v_ms * 3.6 - v_kmh) <= 4.0
    aviation = pursuit_scene(
        OverlayConfig.model_validate({"units": "aviation", "speed_unit": "m/s", "case": "caps"})
    )[1]
    assert aviation.units.speed[1] == "M/S" and aviation.units.height[1] == "FT"
    assert "speed" not in aviation.strip.seconds  # not m/s under m/s
    assert "height" in aviation.strip.seconds  # m under ft as before
    assert aviation.strip.centre["closing_second"] is None
    with pytest.raises(ValueError):
        OverlayConfig.model_validate({"speed_unit": "mph"})


def test_strip_leaves_out_what_does_not_fit():
    """A narrow frame: the strip's middle goes first (range and closing speed go
    back on the line), then the whole strip (and the tags give way to
    blocks)."""
    from flight_replay.scene.overlay.elements import BlockLabel

    four = OverlayConfig.model_validate(
        {"units": "aviation", "strip": {"rows": ["speed", "height", "g", "off_angle"]}}
    )
    _, ov = pursuit_scene(four, size=(640, 540))
    assert ov.strip is not None and ov.strip.centre is None and ov._has_readout()
    _, ov = pursuit_scene(four, size=(400, 540))
    assert ov.strip is None and isinstance(ov.label, BlockLabel)
    _, ov = pursuit_scene(size=(640, 540))  # the default's two values leave room for the middle
    assert ov.strip is not None and ov.strip.centre is not None
    _, ov = pursuit_scene(size=(400, 540))
    assert ov.strip is not None and ov.strip.centre is None and ov._has_readout()


def test_tag_shows_aim_only_and_quietly():
    """The tag: the callsign in its colour tab on the leader side, SCORE and a
    rule; green only while scoring; nothing about being scored on (that is
    the opponent's SCORE)."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import TAG
    from flight_replay.scene.overlay.state import GREEN

    lab = TagLabel(dataclasses.replace(TAG, glass=None), 1.0)  # flat: colours exact
    quiet = Content("A", "", BLUE, {}, craft_state(False, False, True, False, 0.0, 0.6))
    scoring = Content("A", "", BLUE, {}, craft_state(True, False, False, False, 0.5, 0.0))
    alone = Content("A", "", BLUE, {}, None)
    assert lab.spec(quiet) == lab.spec(scoring)  # being scored on changes nothing
    assert lab.spec(alone).width == lab.tab_width(alone) < lab.spec(quiet).width
    ov = pursuit_scene()[1]

    def pixels(c, bar_left):
        spec = lab.spec(c)
        box = (100.0, 100.0, 100.0 + spec.width, 100.0 + spec.height)
        frame = np.zeros((300, 600, 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        lab.draw(pen, 1.0, box, bar_left, (60, 150), (100, 150), c)
        pen.flush()
        return frame, box

    frame, box = pixels(scoring, True)
    assert tuple(int(v) for v in frame[int(box[1]) + 4, int(box[0]) + 4, :3]) == BLUE[:3]
    rule_y = round(box[1] + TAG.pad_top + TAG.value_cap + TAG.rule_gap + TAG.rule / 2)
    rule_x = round(box[0] + lab.tab_width(scoring) + TAG.pad_x + 3)
    assert tuple(int(v) for v in frame[rule_y, rule_x, :3]) == GREEN[:3]
    frame, box = pixels(quiet, False)  # tab on the right
    assert tuple(int(v) for v in frame[int(box[1]) + 4, int(box[2]) - 4, :3]) == BLUE[:3]
    rgb = frame[..., :3].astype(int)
    green = (rgb[..., 1] > rgb[..., 0] + 60) & (rgb[..., 1] > rgb[..., 2] + 30)
    assert not green.any()  # no green while not scoring
    body = rgb[int(box[1]) : int(box[3]), int(box[0]) : int(box[2] - lab.tab_width(quiet))]
    assert body.max() < 140  # SCORE at zero is faint (white at 75/255 over the plate)
    plain = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.0, 0.0))
    assert np.array_equal(pixels(plain, False)[0], frame)  # being scored on draws nothing


def test_glass_plate_is_rounded_frosted_and_lit_from_the_top():
    """A glass plate blurs what is under it, has rounded corners, and its
    coloured tab is lighter at the top than lower down; plate = "flat" keeps
    the square translucent plate."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import TAG

    c = Content("A", "", BLUE, {}, craft_state(True, False, False, False, 0.5, 0.0))
    ov = pursuit_scene()[1]

    def draw(look):
        lab = TagLabel(look, 1.0)
        spec = lab.spec(c)
        box = (100.0, 100.0, 100.0 + spec.width, 100.0 + spec.height)
        frame = np.zeros((300, 600, 4), np.uint8)
        frame[:, ::2] = 255  # fine white stripes: a blur greys them
        frame[..., 3] = 255
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        lab.draw(pen, 1.0, box, True, (60, 150), (100, 150), c)
        pen.flush()
        return frame[..., :3].astype(int), box, lab.tab_width(c)

    glass, box, tw = draw(TAG)
    flat, _, _ = draw(dataclasses.replace(TAG, glass=None))
    x0, y0, _, y1 = (int(v) for v in box)
    corner = (y0 + 1, x0 + 1)
    assert tuple(flat[corner]) == BLUE[:3]  # the flat tab fills its corner
    assert tuple(glass[corner]) != BLUE[:3]  # the glass one is rounded off
    top, low = glass[y0 + 3, x0 + 4], glass[y0 + int(0.8 * (y1 - y0)), x0 + 4]
    assert top.sum() > low.sum() and tuple(low) == BLUE[:3]  # light at the top only
    mid = (y0 + y1) // 2
    xs = slice(x0 + int(tw) + 4, x0 + int(tw) + 14)  # plate between the tab and the text
    assert np.ptp(glass[mid, xs, 0]) < 0.5 * np.ptp(flat[mid, xs, 0])  # the stripes blurred


def test_tag_says_win_in_green_and_keeps_its_width():
    """On a win the tag says WIN in the scoring green with the time after it;
    its width is the same before and after (it is sized for both), and
    win = "box" keeps SCORE boxed in white."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import TAG
    from flight_replay.scene.overlay.state import GREEN_TEXT

    flat = dataclasses.replace(TAG, glass=None)
    before = Content("A", "", BLUE, {}, craft_state(True, False, False, False, 0.9, 0.0))
    won = Content("A", "", BLUE, {}, craft_state(True, True, False, False, 1.0, 0.0))
    ov = pursuit_scene()[1]
    for mode in ("word", "box"):
        lab = TagLabel(flat, 1.0, win=mode)
        assert lab.spec(before) == lab.spec(won)
    word, box = TagLabel(flat, 1.0, win="word"), TagLabel(flat, 1.0, win="box")
    assert word.spec(won).width >= box.spec(won).width  # WIN and the time fit

    def greens(lab):
        spec = lab.spec(won)
        frame = np.zeros((300, 600, 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        lab.draw(pen, 1.0, (100, 100, 100 + spec.width, 100 + spec.height), True,
                 (60, 150), (100, 150), won)  # fmt: skip
        pen.flush()
        rgb = frame[..., :3].astype(int)
        return int((np.abs(rgb - np.array(GREEN_TEXT[:3])).sum(axis=-1) < 30).sum())

    assert greens(word) > 200  # big green letters
    assert greens(box) == 0


def test_marker_brackets_close_in_when_the_zone_takes_the_aircraft():
    """The brackets start further out and faint as the zone takes the
    aircraft and settle in place after ``close_time`` seconds; close_time = 0 puts them in
    place at once; style = "square" draws the plain square."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import draw_marker

    ov = pursuit_scene()[1]

    def extent(closed, style="brackets"):
        frame = np.zeros((400, 400, 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        draw_marker(pen, 1.0, (200, 200), 40.0, 14.0, style, closed)
        pen.flush()
        drawn = frame[..., 3] > 0
        xs = np.nonzero(drawn)[1]
        return (xs.max() - xs.min()) if len(xs) else 0, int(frame[..., 3].max()), drawn

    start, settled = extent(0.05), extent(1.0)
    assert start[0] > settled[0] + 20  # further out at first
    assert start[1] < settled[1]  # and fainter
    assert extent(1.0)[0] == extent(1.7)[0]  # holds still once in place
    corners, square = settled[2], extent(1.0, "square")[2]
    assert corners[200, 146] == 0 and square[200, 146]  # brackets leave the sides open
    ov.config.marker.close_time = 0.0
    assert ov._closed(0, 0.0, 0.0) == 1.0


def test_tag_without_the_callsign_is_a_narrow_tab_and_the_aim_time():
    """[overlay.label] callsign = false: the tab keeps the aircraft's colour
    but no text and is narrow; the SCORE time is drawn as before."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import TAG

    flat = dataclasses.replace(TAG, glass=None)
    c = Content("LONGNAME", "", BLUE, {}, craft_state(True, False, False, False, 0.5, 0.0))
    named, bare = TagLabel(flat, 1.0), TagLabel(flat, 1.0, callsign=False)
    assert bare.tab_width(c) == TAG.bare_tab < named.tab_width(c)
    assert bare.spec(c).width == named.spec(c).width - named.tab_width(c) + TAG.bare_tab
    assert bare.spec(c).height == named.spec(c).height
    ov = pursuit_scene()[1]

    def tab_whites(lab):
        spec = lab.spec(c)
        frame = np.zeros((300, 600, 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        lab.draw(pen, 1.0, (100, 100, 100 + spec.width, 100 + spec.height), True,
                 (60, 150), (100, 150), c)  # fmt: skip
        pen.flush()
        tab = frame[100 : int(100 + spec.height), 100 : int(100 + lab.tab_width(c)), :3]
        return int((tab.astype(int).min(axis=-1) > 200).sum()), frame

    assert tab_whites(named)[0] > 50  # the callsign's letters
    whites, frame = tab_whites(bare)
    assert whites == 0
    assert tuple(int(v) for v in frame[104, 104, :3]) == BLUE[:3]
    # the scene file's key reaches the tag
    cfg = OverlayConfig.model_validate({"label": {"style": "tag", "callsign": False}})
    assert pursuit_scene(cfg)[1].label.callsign is False


def test_tag_hides_its_aim_at_zero_when_asked():
    """score_zero = "hide": at zero the tag is the tab alone; once the aircraft
    scores (or has scored) the SCORE time shows as with "faint"."""
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import TAG

    faint, hide = TagLabel(TAG, 1.0), TagLabel(TAG, 1.0, zero="hide")
    zero = Content("A", "", BLUE, {}, craft_state(False, False, True, False, 0.0, 0.4))
    first = Content("A", "", BLUE, {}, craft_state(True, False, False, False, 0.0, 0.0))
    later = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.3, 0.0))
    alone = Content("A", "", BLUE, {}, None)
    assert hide.spec(zero) == faint.spec(alone)  # the tab alone
    assert faint.spec(zero).width > hide.spec(zero).width
    for c in (first, later):
        assert hide.spec(c) == faint.spec(c)


def test_label_size_scales_every_style():
    """[overlay.label] size: the labels' text, plates and tabs scale with it;
    the default 1 leaves the looks as they are."""
    from flight_replay.scene.overlay.look import BLOCK, CHIP, TAG, scaled_look

    assert scaled_look(TAG, 1.0) is TAG
    big = scaled_look(BLOCK, 1.5)
    assert big.value_cap == 1.5 * BLOCK.value_cap and big.pad_x == 1.5 * BLOCK.pad_x
    assert big.value_font == BLOCK.value_font and big.plate == BLOCK.plate
    assert scaled_look(CHIP, 2.0).lengths == CHIP.lengths  # leader lengths stay
    for style in ("tag", "block", "outline", "chip"):
        sizes = []
        for k in (1.0, 1.5):
            cfg = OverlayConfig.model_validate({"label": {"style": style, "size": k}})
            ov = pursuit_scene(cfg)[1]
            spec = ov.label.spec(ov._label_content(0, 1.0))
            sizes.append((spec.width, spec.height))
        assert sizes[1][0] > 1.3 * sizes[0][0] and sizes[1][1] > 1.3 * sizes[0][1], style
    with pytest.raises(ValueError):
        OverlayConfig.model_validate({"label": {"size": 0}})


def test_marker_in_the_scorers_colour():
    """[overlay.marker] color = "scorer" draws the brackets in the colour
    of the aircraft that scores; the default stays white."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import draw_marker

    ov = pursuit_scene()[1]
    frame = np.zeros((400, 400, 4), np.uint8)
    pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
    draw_marker(pen, 1.0, (200, 200), 40.0, 14.0, "brackets", 1.0, BLUE)
    pen.flush()
    rgb = frame[..., :3].astype(int)
    assert (rgb[..., 2] > rgb[..., 0] + 60).sum() > 100  # blue lines
    assert (rgb.min(axis=-1) > 200).sum() == 0  # nothing white
    assert ov._mark_color(0) == (255, 255, 255, 255)
    cfg = OverlayConfig.model_validate({"marker": {"color": "scorer"}})
    ov = pursuit_scene(cfg)[1]
    assert ov._mark_color(0) == BLUE and ov._mark_color(1)[:3] == (0xD5, 0x5E, 0x00)
    # in a prepared frame the mark round the aircraft scored on is the scorer's colour
    scoring = craft_state(True, False, False, False, 0.4, 0.0)
    scored_on = craft_state(False, False, True, False, 0.0, 0.4)
    for scorer in (0, 1):
        pair = [scoring, scored_on] if scorer == 0 else [scored_on, scoring]
        ov.readouts.states = lambda t, pair=pair: pair
        marks = [m for t in np.arange(0.0, 10.0, 0.5) for m in ov.prepare(float(t)).marks]
        assert marks and all(c == ov._mark_color(scorer) for _, _, c in marks)


def test_insets_sit_over_the_panels_and_labels_keep_off_them():
    """[overlay.inset] with the strip's panels at the sides: a 16:9 picture as
    wide as each panel, just above it; the labels keep off them; one side
    only with aircraft = "first"; none without the strip or when not shown."""
    from flight_replay.scene.overlay.look import INSET, SAFE_GAP

    panels = {"strip": {"layout": "panels"}}
    ov = pursuit_scene(OverlayConfig.model_validate({"inset": {"show": True}, **panels}))[1]
    left, _, right = ov.strip.boxes(ov.safe)
    boxes = ov.insets.boxes
    assert [i for i, _, _ in boxes] == list(ov.pair)
    for (_, b, _), panel in zip(boxes, (left, right), strict=True):
        assert b[0] == panel[0] and b[2] == panel[2]
        assert b[3] == pytest.approx(panel[1] - INSET.gap)
        assert (b[2] - b[0]) / (b[3] - b[1]) == pytest.approx(16 / 9)
        grown = (b[0] - SAFE_GAP, b[1] - SAFE_GAP, b[2] + SAFE_GAP, b[3] + SAFE_GAP)
        assert any(np.allclose(k, grown) for k in ov.keepouts)
    assert boxes[0][2] and not boxes[1][2]
    b0 = boxes[0][1]
    assert ov.insets.size(ov.u) == (round((b0[2] - b0[0]) * ov.u), round((b0[3] - b0[1]) * ov.u))
    one = pursuit_scene(
        OverlayConfig.model_validate({"inset": {"show": True, "aircraft": "first"}, **panels})
    )[1]
    assert [i for i, _, _ in one.insets.boxes] == [one.pair[0]]
    assert pursuit_scene()[1].insets is None
    off = OverlayConfig.model_validate({"inset": {"show": True}, "strip": {"show": False}})
    assert pursuit_scene(off)[1].insets is None


def test_insets_sit_in_the_corners_beside_the_bar():
    """With the strip as one bar in the middle (the default), the pictures
    of place = "panels" are in the bottom corners of the safe area, 16:9, no
    wider than `width` and clear of the bar."""
    from flight_replay.scene.overlay.look import SAFE_GAP

    ov = pursuit_scene(OverlayConfig.model_validate({"inset": {"show": True}}))[1]
    bar = ov.strip.bar(ov.safe)
    (_, a, on_left), (_, b, _) = ov.insets.boxes
    assert on_left and a[0] == ov.safe[0] and b[2] == ov.safe[2]
    assert a[3] == pytest.approx(ov.safe[3]) and b[3] == pytest.approx(ov.safe[3])
    for box in (a, b):
        assert (box[2] - box[0]) / (box[3] - box[1]) == pytest.approx(16 / 9)
        assert box[2] - box[0] <= ov.config.inset.width + 1e-9
    assert a[2] <= bar[0] - SAFE_GAP + 1e-9 and b[0] >= bar[2] + SAFE_GAP - 1e-9


@pytest.mark.parametrize("size", [(540, 540), (540, 675), (540, 960)])
def test_insets_go_above_the_bar_on_a_narrow_frame(size):
    """Where a frame leaves no room beside the bar, the pictures sit above
    it, still in the corners, 16:9, and clear of the bar and of each other."""
    from flight_replay.scene.overlay.look import SAFE_GAP

    ov = pursuit_scene(OverlayConfig.model_validate({"inset": {"show": True}}), size=size)[1]
    bar = ov.strip.bar(ov.safe)
    (_, a, _), (_, b, _) = ov.insets.boxes
    assert a[0] == ov.safe[0] and b[2] == ov.safe[2]
    for box in (a, b):
        assert box[3] <= bar[1] - SAFE_GAP + 1e-9
        assert (box[2] - box[0]) / (box[3] - box[1]) == pytest.approx(16 / 9)
    assert a[2] <= b[0] - SAFE_GAP + 1e-9


def test_subtitle_face_follows_the_title_face():
    """The second line is B612 Regular under the default title face, and a
    title face of the file's own serves both lines unless it names another."""
    from flight_replay.scene.fleet.config import TitleOptions as FleetTitle
    from flight_replay.scene.overlay.config import TitleOptions

    for cls in (TitleOptions, FleetTitle):
        assert cls().second_font() == "B612-Regular.ttf"
        assert cls(font="Mine.ttf").second_font() == "Mine.ttf"
        assert cls(font="Mine.ttf", subtitle_font="Other.ttf").second_font() == "Other.ttf"


def test_insets_draw_the_picture_symbols_edge_and_tab():
    """Each picture is drawn in its box with the HUD symbols over it (the
    nose symbol at the centre), the rim or a line in the aircraft's colour,
    and the callsign's tab in its top corner on the aircraft's side."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.cockpit import CockpitPicture
    from flight_replay.scene.overlay.look import INSET

    def frame_with(options, name="tab", frame="glass"):
        options = {"name": name, "frame": frame, **options}
        ov = pursuit_scene(OverlayConfig.model_validate({"inset": {"show": True, **options}}))[1]
        w, h = ov.insets.size(ov.u)
        grey = np.full((h, w, 4), (90, 90, 90, 255), np.uint8)
        pic = CockpitPicture(grey, np.eye(3), np.array([20.0, 0.0, 0.0]))
        frame = np.zeros((ov.size[1], ov.size[0], 4), np.uint8)
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        ov.insets.draw(pen, ov.u, {i: pic for i in ov.insets.aircraft},
                       {0: "A", 1: "B"}, {0: BLUE, 1: (213, 94, 0, 255)})  # fmt: skip
        pen.flush()
        return ov, frame[..., :3].astype(int)

    ov, rgb = frame_with({"symbols": "none"})
    u = ov.u
    (_, b, _), (_, b2, _) = ov.insets.boxes
    x0, y0, x1, y1 = (round(v * u) for v in b)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    ty = round(0.8 * INSET.tab_height * u)  # low in the tab: under its light
    assert tuple(rgb[cy, cx]) == (90, 90, 90)  # the picture
    assert tuple(rgb[y0 + ty, x0 + 3]) == BLUE[:3]  # the tab, top left on the left
    bx1 = round(b2[2] * u)
    assert tuple(rgb[round(b2[1] * u) + ty, bx1 - 4]) == (213, 94, 0)  # top right on the right
    assert rgb[int(b[1] * u), int(b[0] * u)].sum() == 0  # rounded corner
    assert rgb[y0, cx].sum() > 3 * 90  # the rim, lighter than the picture
    _, with_symbols = frame_with({})
    near = (slice(cy - 4, cy + 5), slice(cx - 4, cx + 5))
    assert with_symbols[near].max() - rgb[near].max() > 60  # the nose symbol at the centre
    _, line = frame_with({"symbols": "none", "frame": "line"})
    assert tuple(line[cy, x0]) == BLUE[:3]  # the edge in the aircraft's colour
    # the default: no callsign, the edge in the colour
    ov, plain = frame_with({"symbols": "none"}, name="none", frame="line")
    (_, b, _), _ = ov.insets.boxes
    x0, y0, x1, y1 = (round(v * ov.u) for v in b)
    assert tuple(plain[(y0 + y1) // 2, x0]) == BLUE[:3]
    assert tuple(plain[y0 + ty, x0 + 8]) == (90, 90, 90)  # the picture where the tab was
    assert ov.config.inset.name == "none" and ov.config.inset.frame == "line"


def test_tempo_captions_and_tape_sit_above_the_strip():
    from flight_replay.scene.tempo import Tempo, TimeMap

    tempo = TimeMap([Tempo(3.0, 4.0, 0.25, 0.5, caption="a quarter speed")])
    for style in ("tape", "readout"):
        cfg = OverlayConfig.model_validate({"tempo": {"style": style}})
        _, ov = pursuit_scene(cfg, tempo=tempo)
        top = min(b[1] for b in ov.strip.boxes(ov.safe) if b)
        boxes = ov.cue.boxes(ov.safe, ov.frame, ov.safe[1], True)
        low = [b for b in boxes if b[3] > ov.safe[3] / 2]  # the tape and the captions
        assert low and all(b[3] <= top for b in low)


def test_strip_only_with_exactly_two_aircraft():
    """A third aircraft would have no panel: no strip, and the labels are
    blocks with their values."""
    from flight_replay.scene.overlay.elements import BlockLabel

    _, ov = pursuit_scene(third=True)
    assert ov.pair is not None and ov.strip is None and isinstance(ov.label, BlockLabel)


def test_strip_widths_hold_what_the_flight_shows():
    """A tab as wide as the longer callsign; a value cell as wide as ``--``
    and as the widest value; the tag as wide as the longest SCORE time of the
    flight (it keeps counting after a win)."""
    from flight_replay.hud.typeset import Face
    from flight_replay.scene.overlay.elements import Strip, TagLabel
    from flight_replay.scene.overlay.look import STRIP, TAG

    def strip(callsigns, template="0"):
        return Strip(STRIP, ["speed"], {"speed": "KT"}, {"speed": template},
                     {"speed": ("m/s", "0")}, callsigns)  # fmt: skip

    tab = Face(STRIP.tab_font, STRIP.tab_cap)
    short, long = strip(["A", "B"]), strip(["Blue", "101"])
    widest = max(tab.width(c) for c in "AB") + 2 * STRIP.tab_pad
    assert short.tab_w == pytest.approx(max(STRIP.tab_w, widest))
    assert long.tab_w >= tab.width("Blue") + 2 * STRIP.tab_pad
    assert long.panel_w - short.panel_w == pytest.approx(long.tab_w - short.tab_w)
    value = Face(STRIP.value_font, STRIP.value_cap)
    assert short.cells[0][1] >= value.width("--") > value.width("0")
    assert strip(["A", "B"], "000").cells[0][1] == pytest.approx(value.width("000"))
    assert TagLabel(TAG, 1.0, template="00.0").score_w > TagLabel(TAG, 1.0).score_w
    zone = {**SCORING_ZONE, "win_time": 0.3}
    _, ov = pursuit_scene(OverlayConfig.model_validate({"scoring": zone}))
    most = max(float(np.nanmax(ov.measures.score[i])) for i in ov.pair)
    assert most > 0.3  # counted on after the win
    assert ov.readouts.score_template() == "0" * len(f"{int(most)}") + ".0"


def test_strip_never_says_the_same_unit_twice():
    _, ov = pursuit_scene(OverlayConfig.model_validate({"units": "aviation", "range_unit": "m"}))
    c = ov.strip.centre
    assert c["range_second"] is None and c["closing_second"] is not None  # m under m: once
    _, ov = pursuit_scene(
        OverlayConfig.model_validate({"units": "aviation", "strip": {"second": "aviation"}})
    )
    c = ov.strip.centre
    assert ov.strip.seconds == {} and c["range_second"] is None and c["closing_second"] is None


def test_insets_sit_in_the_bottom_corners_without_the_strip():
    """[overlay.inset] place = "corners": the pictures are `width` wide in
    the safe area's bottom corners, the first aircraft's on the left, with
    or without the strip."""
    cfg = {"inset": {"show": True, "place": "corners", "width": 400}, "strip": {"show": False}}
    ov = pursuit_scene(OverlayConfig.model_validate(cfg))[1]
    assert ov.strip is None
    (i0, b0, left0), (i1, b1, left1) = ov.insets.boxes
    assert (i0, i1) == tuple(ov.pair) and left0 and not left1
    x0, _, x1, y1 = ov.safe
    for b in (b0, b1):
        assert b[2] - b[0] == pytest.approx(400) and b[3] == pytest.approx(y1)
        assert (b[2] - b[0]) / (b[3] - b[1]) == pytest.approx(16 / 9)
    assert b0[0] == pytest.approx(x0) and b1[2] == pytest.approx(x1)
    assert ov.camera_keepout() is not None  # the framing keeps off them as over the strip
    asked = OverlayConfig.model_validate({"inset": {"show": True, "place": "corners"}})
    with_strip = pursuit_scene(asked)[1]
    assert with_strip.strip is not None
    assert with_strip.insets.boxes[0][1][3] == pytest.approx(with_strip.safe[3])


def test_viewfinder_marks_stay_inside_the_picture():
    """[models.NAME.view] symbols = "viewfinder": four corner brackets and a
    cross of four strokes, all inside the picture."""
    from flight_replay.scene.overlay.inset import viewfinder

    class Recorder:
        def __init__(self):
            self.lines = []

        def polyline(self, points, *_, **__):
            self.lines.append(list(points))

        def line(self, p0, p1, *_, **__):
            self.lines.append([p0, p1])

    pen = Recorder()
    viewfinder(pen, (100.0, 50.0, 580.0, 320.0), 2.0)
    assert len(pen.lines) == 8
    for x, y in (p for line in pen.lines for p in line):
        assert 100.0 < x < 580.0 and 50.0 < y < 320.0
    # an aircraft in view gets a box, never smaller than a mark; one off the picture gets none
    seen = ((1, 0.5, 0.5, 0.001), (2, 1.2, 0.5, 0.05))
    viewfinder(pen, (100.0, 50.0, 580.0, 320.0), 2.0, seen, {1: (1, 0, 0, 1)})
    assert len(pen.lines) == 17
    box = pen.lines[-1]
    assert len(box) == 4 and box[1][0] - box[0][0] == pytest.approx(2 * 0.05 * 270.0)


def test_tag_names_the_aircraft_where_the_strip_does_not():
    """[overlay.label] callsign left to its default: out of the tag where the
    strip names the aircraft, in it without the strip; true and false say so
    either way."""
    from flight_replay.scene.overlay.elements import TagLabel

    def named(options: dict) -> bool:
        ov = pursuit_scene(OverlayConfig.model_validate(options))[1]
        assert isinstance(ov.label, TagLabel)
        return ov.label.callsign

    assert named({}) is False
    assert named({"label": {"callsign": True}}) is True
    assert named({"strip": {"show": False}, "label": {"style": "tag"}}) is True
    assert named({"strip": {"show": False}, "label": {"style": "tag", "callsign": False}}) is False


def test_tag_stands_on_a_shadow_with_its_leader_in_the_colour():
    """The tag of identity = "leader": no plate and no tab, its leader in the
    aircraft's colour; without the callsign it is as wide as Score alone, and
    backing = "plate" with identity = "tab" is the tag of before."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content, TagLabel
    from flight_replay.scene.overlay.look import BARE_TAG, TAG, tint

    ov = pursuit_scene()[1]
    lab = ov.label
    assert isinstance(lab, TagLabel) and lab.identity == "stain" and lab.look.shadow is not None
    assert lab.word == "Score"
    old = pursuit_scene(
        OverlayConfig.model_validate(
            {"case": "caps", "label": {"backing": "plate", "identity": "tab"}}
        )
    )[1].label
    assert old.identity == "tab" and old.look.shadow is None and old.word == "SCORE"
    c = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.4, 0.0))
    bare = TagLabel(BARE_TAG, 1.0, callsign=False, identity="leader")
    named = TagLabel(BARE_TAG, 1.0, callsign=True, identity="leader")
    tab = TagLabel(TAG, 1.0, callsign=False)
    assert bare.tab_width(c) == 0.0 and named.tab_width(c) > 0.0
    assert bare.spec(c).width == pytest.approx(tab.spec(c).width - TAG.bare_tab)
    spec = bare.spec(c)
    box = (100.0, 100.0, 100.0 + spec.width, 100.0 + spec.height)
    frame = np.zeros((300, 600, 4), np.uint8)
    frame[..., :3] = 120  # a mid grey: a plate would darken it
    frame[..., 3] = 255
    pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
    bare.draw(pen, 1.0, box, True, (40, 150), (95, 150), c)
    pen.flush()
    rgb = frame[..., :3].astype(int)
    assert tuple(rgb[150, 70]) == tint(BLUE, 0.25)[:3]  # the leader in the colour
    assert tuple(rgb[int(box[1]) + 2, int(box[2]) - 2]) == (120, 120, 120)  # no plate
    assert pen.plain_shadow is None  # the tag's shadow is its own
    assert rgb[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])].max() > 230  # white text


def test_tag_is_a_capsule_stained_where_its_aircraft_is():
    """The default tag (2026-12-24, identity = "stain"): a capsule of glass,
    no leader, the aircraft's colour at the end beside the aircraft and
    along the capsule as the aircraft passes over it."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.scene.overlay.elements import Content

    ov = pursuit_scene()[1]
    lab = ov.label
    assert lab.identity == "stain" and lab.look.glass is not None
    c = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.4, 0.0))
    spec = lab.spec(c)
    box = (200.0, 100.0, 200.0 + spec.width, 100.0 + spec.height)
    y = int((box[1] + box[3]) / 2)

    def blue_along(aircraft_x):
        frame = np.zeros((300, 600, 4), np.uint8)
        frame[..., :3] = 120
        frame[..., 3] = 255
        pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
        edge = box[0] if aircraft_x < box[0] else box[2]
        lab.draw(pen, 1.0, box, True, (aircraft_x, 140.0), (edge, 140.0), c)
        pen.flush()
        rgb = frame[..., :3].astype(int)
        assert tuple(rgb[140, 150]) == (120, 120, 120)  # no leader is drawn
        return (rgb[y - 20, :, 2] - rgb[y - 20, :, 0])[int(box[0]) + 4 : int(box[2]) - 4]

    left, right, over = blue_along(100.0), blue_along(500.0), blue_along(sum(box[::2]) / 2)
    n = len(left)
    assert left[: n // 6].mean() > 40 and left[-n // 6 :].mean() < 15  # at the end beside it
    assert right[-n // 6 :].mean() > 40 and right[: n // 6].mean() < 15
    assert over[n // 2 - 5 : n // 2 + 5].mean() > max(over[:5].mean(), over[-5:].mean()) + 20


def test_units_and_words_in_lower_case_by_default():
    """[overlay] case: mixed writes m/s, m, g and Score, Opp, Angle; caps as before."""
    mixed = pursuit_scene(
        OverlayConfig.model_validate({"strip": {"rows": ["speed", "g", "off_angle"]}})
    )[1]
    assert [mixed.readouts.unit(f) for f in ("speed", "g", "off_angle")] == [
        "m/s", "g", "° Angle",
    ]  # fmt: skip
    caps = pursuit_scene(OverlayConfig.model_validate({"case": "caps"}))[1]
    assert [caps.readouts.unit(f) for f in ("speed", "g", "off_angle")] == [
        "M/S", "G", "° ANGLE",
    ]  # fmt: skip
    block = {"label": {"style": "block"}, "strip": {"show": False}}
    assert pursuit_scene(OverlayConfig.model_validate(block))[1].label.score_word == "Score"
    assert (
        pursuit_scene(OverlayConfig.model_validate({**block, "case": "caps"}))[1].label.opp_word
        == "OPP"
    )


def test_trails_run_under_glass_and_are_cut_elsewhere():
    """[overlay.trail] plates: "under" (default) leaves the trails uncut at
    tags and a strip of glass; without glass, and with "cut", every block
    cuts them as before."""

    def cut_round(config):
        ov = pursuit_scene(OverlayConfig.model_validate(config))[1]
        seen = []
        ov._trails = lambda canvas, t, marks, coverage, plates: seen.append(len(plates))
        frame = np.zeros((ov.size[1], ov.size[0], 4), np.uint8)
        ov.draw(frame, 5.0)
        return seen[0]

    los = {"line_of_sight": {"readout": False}}
    assert cut_round(los) == 0  # two tags and the bar, all glass
    assert cut_round({**los, "trail": {"plates": "cut"}}) == 3
    assert cut_round({**los, "plate": "flat"}) == 3
    assert cut_round({**los, "label": {"identity": "leader"}}) == 2  # text on a shadow
    assert cut_round({**los, "label": {"identity": "tab", "backing": "plate"}}) == 0

    def cut_at_bar(config):  # the cuts that hold on every frame: is the bar one of them?
        ov = pursuit_scene(OverlayConfig.model_validate(config))[1]
        x0, y0, x1, y1 = (v * ov.u for v in ov.strip.bar(ov.safe))
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        cuts = ov._fixed_cuts()
        assert cuts  # the clock, at least
        return any(c[0] < mx < c[2] and c[1] < my < c[3] for c in cuts)

    assert not cut_at_bar({})
    assert cut_at_bar({"trail": {"plates": "cut"}})
    assert cut_at_bar({"plate": "flat"})


def test_bar_is_stained_with_each_colour_at_its_ends():
    """The strip's bar: the first aircraft's colour at its left end and the
    second's at its right, gone by the middle; the callsigns in white."""
    import skia

    from flight_replay.hud.draw import Pen

    ov = pursuit_scene(OverlayConfig.model_validate({"plate": "flat"}))[1]
    frame = np.zeros((ov.size[1], ov.size[0], 4), np.uint8)
    frame[..., :3] = 128
    frame[..., 3] = 255
    before = frame[..., :3].astype(int).copy()
    pen = Pen(skia.Surface(frame).getCanvas(), ov.style)
    ov._draw_strip(pen, 5.0)
    pen.flush()
    rgb = frame[..., :3].astype(int)
    x0, y0, x1, y1 = (round(v * ov.u) for v in ov.strip.bar(ov.safe))
    y = y0 + 4  # above the text
    left, right, mid = rgb[y, x0 + 6], rgb[y, x1 - 6], rgb[y, (x0 + x1) // 2]
    assert left[2] > left[0] + 40  # blue at the left end
    corner = rgb[y0 + 1, x0 + 1]  # the flat plate is square, and so is its stain
    assert corner[2] > corner[0] + 40
    assert right[0] > right[2] + 40  # vermillion at the right end
    assert abs(int(mid[0]) - int(mid[2])) < 8  # no colour in the middle
    assert np.array_equal(rgb[y0 - 3], before[y0 - 3])  # nothing above the bar
    assert rgb[y0:y1, x0 : x0 + 60].max() > 230  # the callsign, white
