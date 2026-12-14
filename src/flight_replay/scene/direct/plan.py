"""Choosing the shots of a duel clip from what the viewer would see.

Every candidate camera (fits from several sides and heights, tops, chases
of either aircraft) is evaluated at every planning sample by the picture
it gives (``frame_cost``): the aircraft that must be seen out of the
frame, cut by its edge, under a cockpit picture, drawn too small or too
large, overlapping each other, the view turning, moving or zooming fast;
at a scoring moment, both aircraft in the picture count double. Apart from
the cost, each sample has a "story" value: a view over the shoulder of the
aircraft that scores or is behind, with both in the picture, which shows
who attacks whom; the pace weighs it (calm: not at all, lively: most),
against the cost of changing shot. A plan is a series of
shots joined by cuts; its cost is the sum of its shots' samples plus a
cost per change, more when the two aircraft swap sides on screen across
the cut or the cut joins two nearly equal views (a jump cut). The planner
finds the cheapest plan (``auto``) by dynamic programming over candidate
change times every ``STEP_S`` seconds, keeping every shot at least the
pace's minimum length and never changing inside a scoring interval, near
the win or at a pass. ``single_fit`` (the best one fit for the whole clip)
and ``greedy`` (a camera per phase of the fight, by fixed rules) are
simpler plans to compare it with.

Bearings are taken from the fight's own axis (its horizontal extent's
main direction), so a fight turned about the vertical or mirrored is
filmed the same way.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from flight_replay.scene.camera import (
    CameraMode,
    Chase,
    Director,
    Fit,
    Shot,
    Top,
    Tracks,
    View,
    _orientation,
)
from flight_replay.scene.direct.measure import TINY_PX, rates, see
from flight_replay.scene.tempo import TimeMap

STEP_S = 0.5  # spacing of the times a shot may change at
SAMPLE_S = 0.1  # spacing of the planning samples, flight seconds
# pace: least shot length (s), cost of a change, weight of the attacker's view,
# weight of a view turning faster than 45 deg/s (a chase in a hard turn)
PACES = {"calm": (4.0, 3.0, 0.0, 1.5), "normal": (2.5, 1.5, 1.0, 1.0),
         "lively": (1.8, 0.8, 2.0, 0.3)}  # fmt: skip
CLOSENESS = {"far": 50.0, "medium": 90.0, "close": 140.0}  # wanted drawn size, pixels
NEAR_WIN_S = 0.5
NEAR_PASS_S = 0.3


@dataclass
class Fight:
    """What the planner knows of a duel clip."""

    tracks: Tracks
    size: tuple[int, int]
    start: float
    end: float
    scoring: list[tuple[str, float, float]]  # who scores, from, to
    win: tuple[str, float] | None
    passes: list[float]  # times of closest approach at each merge
    behind: list[tuple[str, str, float, float]]  # who is behind whom, from, to
    tempo: TimeMap | None = None  # slow motion and holds (None: none, speed 1)
    zones: tuple = ()  # the overlay's zones, device units (Scene.screen_zones)
    times: np.ndarray = field(init=False)  # flight time of each planning sample
    video: np.ndarray = field(init=False)  # its video time from the clip's start
    video_s: float = field(init=False)  # the clip's length in video seconds

    def __post_init__(self) -> None:
        # Samples are evenly spaced in video time: lengths, rates and the
        # distance to the win are what the viewer sees, whatever the speed,
        # slow motion or holds.
        tm = self.tempo if self.tempo is not None else TimeMap()
        self.tempo = tm
        p0, p1 = tm.clip_span(self.start, self.end)
        self._p0 = p0
        self.video_s = (p1 - p0) / tm.speed
        n = max(round(self.video_s / SAMPLE_S), 1)
        self.video = np.arange(n) * self.video_s / n
        self.times = np.array([float(tm.flight(p0 + v * tm.speed)) for v in self.video])

    def video_of(self, t: float) -> float:
        """Video seconds from the clip's start to flight time ``t``."""
        return (self.tempo.pace(t, "left") - self._p0) / self.tempo.speed

    @property
    def keys(self) -> list[str]:
        return self.tracks.keys

    def required(self) -> np.ndarray:
        """(N, A): an aircraft must be seen while it has data."""
        out = np.zeros((len(self.times), len(self.keys)), bool)
        for j, s in enumerate(self.tracks.subjects):
            out[:, j] = (self.times >= s.span[0]) & (self.times <= s.span[1])
        return out

    def points(self) -> np.ndarray:
        """(A, N, 3) positions at the samples; NaN where an aircraft has no data
        (the cameras hold its last position, the viewer no longer sees it)."""
        idx = list(range(len(self.keys)))
        p = self.tracks.positions(idx, self.times)
        p[~self.required().T] = np.nan
        return p

    def axis(self) -> float:
        """The fight's main horizontal direction, degrees from north, with its
        sense from the first aircraft's mean velocity along it."""
        p = self.points().reshape(-1, 3)[:, :2]
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < 3:
            return 0.0
        c = p - p.mean(axis=0)
        w, v = np.linalg.eigh(c.T @ c)
        ax = v[:, np.argmax(w)]
        a = self.tracks.positions([0], self.times)[0][:, :2]
        a = a[np.isfinite(a).all(axis=1)]
        if len(a) > 1 and float((a[-1] - a[0]) @ ax) < 0:
            ax = -ax
        return math.degrees(math.atan2(ax[1], ax[0])) % 360

    def protected(self, k: int) -> bool:
        """No change at sample ``k``: inside a scoring interval, within half a
        second of video of the win (as ``scene check`` counts it), at a pass,
        or inside a hold (the flight stands still: a shot starts at a flight
        time)."""
        t = float(self.times[k])
        if k > 0 and t <= self.times[k - 1]:  # inside a hold
            return True
        if k + 1 < len(self.times) and self.times[k + 1] <= t:  # a hold's first sample
            return True
        if any(a < t < b for _, a, b in self.scoring):
            return True
        if self.win is not None and abs(self.video[k] - self.video_of(self.win[1])) <= NEAR_WIN_S:
            return True
        return any(abs(t - p) < NEAR_PASS_S for p in self.passes)


def fight_of(scene, tracks: Tracks | None = None) -> Fight:
    """The planner's facts of a resolved ``Scene``."""
    from flight_replay.scene.events import fight_events, from_scene

    tracks = tracks or scene.tracks()
    if tracks.keepout is None:
        tracks.keepout = scene.camera_keepout()
    ev = fight_events(from_scene(scene)).get("duel") or {}
    scoring = [(s["aircraft"], s["start"], s["end"]) for s in ev.get("scoring", [])]
    win = ev.get("winner")
    passes = [m["t"] for m in ev.get("merges", [])]
    behind = [(b["behind"], b["of"], b["start"], b["end"]) for b in ev.get("behind", [])]
    return Fight(tracks, scene.size, scene.start, scene.end, scoring,
                 (win["aircraft"], win["t"]) if win else None, passes, behind,
                 scene.tempo, scene.screen_zones())  # fmt: skip


def candidates(fight: Fight, closeness: str = "medium") -> list[CameraMode]:
    """The cameras the planner chooses from."""
    axis = fight.axis()
    out: list[CameraMode] = []
    for off in range(0, 360, 45):
        for elev in (15.0, 35.0):
            out.append(Fit(bearing=round((axis + off) % 360, 1), elevation=elev, margin=0.25))
    for off in (90.0, 270.0):
        out.append(Top(up=round((axis + off) % 360, 1), margin=0.3))
    want = CLOSENESS[closeness]
    h = fight.size[1]
    for j, key in enumerate(fight.keys):
        r = float(fight.tracks.radius[j])
        for fov in (50.0, 65.0):
            rng = r * h / (want * math.tan(math.radians(fov) / 2))
            rng = float(np.clip(rng, 8.0, 80.0))
            for bearing in (-35.0, 0.0, 35.0):
                out.append(Chase(target=key, range=round(rng, 1), elevation=15.0,
                                 bearing=bearing, fov=fov))  # fmt: skip
    return out


@dataclass
class Looked:
    """One candidate's views at the planning samples, and what they show."""

    views: list[View]
    cost: np.ndarray  # per sample
    story: np.ndarray  # per sample: how well it shows who attacks whom (see ``frame_cost``)
    spin: np.ndarray  # per sample: how much faster than 45 deg/s the view turns, / 45
    motion: np.ndarray  # the part of ``cost`` from the eye moving or zooming since the last sample
    side: np.ndarray  # x of aircraft 0 minus x of aircraft 1 on screen (NaN: not both in)


def frame_cost(fight: Fight, views: Sequence[View], closeness: str = "medium") -> Looked:
    """Cost of each sample's picture (per second of it)."""
    tr = fight.tracks
    idx = list(range(len(tr.keys)))
    points = fight.points()
    boxes = tr.keepout.boxes if tr.keepout is not None else ()
    seen = see(views, points, tr.radius, fight.size, boxes, fight.zones)
    req = fight.required()
    n = len(fight.times)
    dt = SAMPLE_S
    turn, eye, zoom = rates(views, seen, dt, np.zeros(n, bool))
    key_moment = np.zeros(n, bool)
    for _, a, b in fight.scoring:
        key_moment |= (fight.times >= a - 0.3) & (fight.times <= b + 0.3)
    if fight.win is not None:
        key_moment |= np.abs(fight.times - fight.win[1]) <= NEAR_WIN_S
    weight = np.where(key_moment, 2.0, 1.0)
    want = CLOSENESS[closeness]
    h = fight.size[1]
    cost = np.zeros(n)
    for j in idx:
        r = req[:, j]
        out = r & ~seen.inside[:, j]
        cut = r & seen.inside[:, j] & ~seen.whole[:, j]
        size = np.maximum(seen.size[:, j], 1e-3)
        small = np.where(r & seen.inside[:, j], np.maximum(np.log(want / size), 0.0), 0.0)
        big = np.where(r & seen.inside[:, j], np.maximum(np.log(size / (0.3 * h)), 0.0), 0.0)
        tiny = r & seen.inside[:, j] & (seen.size[:, j] < TINY_PX)
        cost += weight * (10.0 * out + 2.0 * cut + 3.0 * (r & seen.under[:, j]) + 5.0 * tiny)
        cost += 1.0 * (r & seen.zone[:, j])  # under the title, clock or strip
        cost += 0.5 * small + 1.0 * big
    cost += np.where(key_moment, 3.0, 1.5) * seen.overlap
    # crowded: two aircraft drawn close together on screen (seen nearly along
    # the line between them), short of overlapping
    apart = _apart(seen, fight.size)
    cost += 0.5 * np.clip(1.0 - apart / 3.0, 0.0, 1.0) * ~seen.overlap
    spin = np.maximum(turn - 45.0, 0.0) / 45.0
    motion = np.maximum(eye - 1.0, 0.0) + 0.5 * np.maximum(zoom - 1.0, 0.0)
    cost += motion
    # who attacks whom: over the scoring aircraft's shoulder while it scores
    # (1 a second), over the attacker's while it is behind (0.5); only when both
    # are clearly seen: whole in the picture, not tiny, apart on screen
    clear = ((seen.whole | ~req).all(axis=1) & ((seen.size >= 2 * TINY_PX) | ~req).all(axis=1)
             & (apart >= 2.0))  # fmt: skip
    story = np.zeros(n)
    spans = [(who, a, b, 1.0) for who, a, b in fight.scoring]
    spans += [(who, a, b, 0.5) for who, _, a, b in fight.behind]
    for who, a, b, gain in spans:
        if who not in tr.keys:
            continue
        i = tr.keys.index(who)
        m = (fight.times >= a) & (fight.times <= b)
        if not m.any():
            continue
        heads = tr.headings(i, fight.times[m])
        fwd = np.array([v.basis()[0] for k, v in enumerate(views) if m[k]])
        flat = fwd * np.array([1.0, 1.0, 0.0])
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)
        over = (flat * heads).sum(axis=1) > math.cos(math.radians(50))
        story[m] = np.maximum(story[m], gain * (over & clear[m]))
    side = np.where(seen.inside[:, :2].all(axis=1), seen.xy[:, 0, 0] - seen.xy[:, 1, 0], np.nan)
    return Looked(list(views), cost * dt, story * dt, spin * dt, motion * dt, side)


def _apart(seen, size: tuple[int, int]) -> np.ndarray:
    """(N,) the two nearest aircraft's distance on screen in units of the sum
    of their drawn radii (inf where fewer than two are in the picture)."""
    w, h = size
    n, a = seen.inside.shape
    out = np.full(n, np.inf)
    px = np.stack([seen.xy[..., 0] * w / 2, seen.xy[..., 1] * h / 2], axis=-1)
    for i in range(a):
        for j in range(i + 1, a):
            both = seen.inside[:, i] & seen.inside[:, j]
            d = np.linalg.norm(px[:, i] - px[:, j], axis=-1)
            r = np.maximum((seen.size[:, i] + seen.size[:, j]) / 2, 1e-6)
            out = np.where(both, np.minimum(out, d / r), out)
    return out


def look(fight: Fight, cams: Sequence[CameraMode], closeness: str = "medium") -> list[Looked]:
    return [frame_cost(fight, [c.view(float(t), fight.tracks) for t in fight.times], closeness)
            for c in cams]  # fmt: skip


def _angle(a: View, b: View) -> float:
    m = _orientation(a).T @ _orientation(b)
    return math.degrees(math.acos(float(np.clip((np.trace(m) - 1) / 2, -1.0, 1.0))))


def change_cost(x: Looked, y: Looked, k: int, base: float) -> float:
    """Cost of cutting from ``x`` to ``y`` at sample ``k``."""
    c = base
    sx, sy = x.side[max(k - 1, 0)], y.side[k]
    if np.isfinite(sx) and np.isfinite(sy) and abs(sx) > 0.1 and abs(sy) > 0.1 and sx * sy < 0:
        c += 3.0
    a, b = x.views[max(k - 1, 0)], y.views[k]
    if _angle(a, b) < 25.0:
        da = float(np.linalg.norm(a.target - a.eye))
        db = float(np.linalg.norm(b.target - b.eye))
        if 0.6 < da / max(db, 1e-6) < 1.6:
            c += 2.0  # a jump cut: nearly the same picture
    return c


@dataclass
class Plan:
    shots: list[Shot]
    cost: float
    names: list[str]


def _describe(cam: CameraMode) -> str:
    if isinstance(cam, Chase):
        return f"chase {cam.target} b{cam.bearing:+.0f} fov{cam.fov:.0f}"
    if isinstance(cam, Top):
        return f"top up{cam.up}"
    if isinstance(cam, Fit):
        return f"fit {cam.bearing:.0f}/{cam.elevation:.0f}"
    return cam.name


def _boundaries(fight: Fight) -> list[int]:
    """Sample indices where a shot may start (0 always)."""
    n = len(fight.times)
    per = max(round(STEP_S / SAMPLE_S), 1)
    out = [0]
    for k in range(per, n, per):
        if not fight.protected(k):
            out.append(k)
    return out


def auto(fight: Fight, cams: Sequence[CameraMode], looked: Sequence[Looked],
         pace: str = "normal") -> Plan:  # fmt: skip
    """The cheapest series of shots (cuts only)."""
    min_s, base, tell, dizzy = PACES[pace]
    n = len(fight.times)
    per = [x.cost - tell * x.story + dizzy * x.spin for x in looked]
    cum = np.stack([np.concatenate([[0.0], np.cumsum(v)]) for v in per])  # (C, n+1)
    # a shot's first sample: the move from the sample before was never shown
    entry = np.stack([x.motion + dizzy * x.spin for x in looked])  # (C, n)
    vid = np.append(fight.video, fight.video_s)
    nc = len(cams)
    bounds = [*_boundaries(fight), n]
    nb = len(bounds)
    best = np.full((nb, nc), np.inf)
    back: dict[tuple[int, int], tuple[int, int]] = {}
    trans: dict[int, np.ndarray] = {}

    def tmat(bi: int) -> np.ndarray:
        if bi not in trans:
            k = bounds[bi]
            m = np.array([[change_cost(looked[a], looked[b], k, base) if a != b else np.inf
                           for b in range(nc)] for a in range(nc)])  # fmt: skip
            trans[bi] = m
        return trans[bi]

    for j in range(1, nb):
        kj = bounds[j]
        for i in range(j):
            ki = bounds[i]
            whole = i == 0 and j == nb - 1
            if vid[kj] - vid[ki] < min_s - 1e-9 and not whole:
                continue
            seg = cum[:, kj] - cum[:, ki] - entry[:, ki]
            if i == 0:
                total = seg
                for c in range(nc):
                    if total[c] < best[j, c]:
                        best[j, c] = total[c]
                        back[(j, c)] = (-1, -1)
                continue
            if not np.isfinite(best[i]).any():
                continue
            m = best[i][:, None] + tmat(i)  # from (rows) to (columns)
            frm = np.argmin(m, axis=0)
            total = m[frm, np.arange(nc)] + seg
            for c in range(nc):
                if total[c] < best[j, c]:
                    best[j, c] = total[c]
                    back[(j, c)] = (i, int(frm[c]))
    c = int(np.argmin(best[nb - 1]))
    cost = float(best[nb - 1, c])
    j = nb - 1
    seq = []
    while j > 0:
        i, pc = back[(j, c)]
        start = bounds[i] if i >= 0 else 0
        seq.append((start, c))
        if i <= 0:
            break
        j, c = i, pc
    seq.reverse()
    shots = [Shot(float(fight.times[k]) if k else fight.start, cams[c]) for k, c in seq]
    return Plan(shots, cost, [_describe(cams[c]) for _, c in seq])


def single_fit(fight: Fight, cams: Sequence[CameraMode], looked: Sequence[Looked]) -> Plan:
    """The best single fit for the whole clip."""
    fits = [i for i, c in enumerate(cams) if isinstance(c, Fit)]
    i = min(fits, key=lambda i: float((looked[i].cost + looked[i].spin).sum()))
    return Plan([Shot(fight.start, cams[i])], float(looked[i].cost.sum()), [_describe(cams[i])])


def greedy(fight: Fight, cams: Sequence[CameraMode], looked: Sequence[Looked],
           pace: str = "normal") -> Plan:  # fmt: skip
    """Fixed rules: a side fit (the best fit) while nobody is behind; over
    the attacker's shoulder (its best chase) from a little before it gets
    behind or scores to the end of that; no change shorter than the pace's
    minimum or at a protected time."""
    min_s = PACES[pace][0]
    fit = single_fit(fight, cams, looked).shots[0].camera
    spans = [(who, a, b) for who, _, a, b in fight.behind] + list(fight.scoring)
    spans.sort(key=lambda s: s[1])
    vid = np.append(fight.video, fight.video_s)
    n = len(fight.times)
    starts = [0]
    shots: list[Shot] = [Shot(fight.start, fit)]
    names = [_describe(fit)]

    def index(t: float) -> int:
        return min(int(np.searchsorted(fight.times, t)), n - 1)

    for who, a, b in spans:
        k0 = index(a)
        while k0 > 0 and vid[index(a)] - vid[k0] < 1.0:  # a second of video before
            k0 -= 1
        while k0 > 0 and fight.protected(k0):
            k0 -= 1
        k1 = index(b)
        if vid[k0] - vid[starts[-1]] < min_s or fight.video_s - vid[k0] < min_s:
            continue
        if vid[k1] - vid[k0] < 1.0:
            continue
        chases = [i for i, c in enumerate(cams) if isinstance(c, Chase) and c.target == who]
        i = min(chases, key=lambda i: float((looked[i].cost + looked[i].spin)[k0:k1].sum()))
        if shots[-1].camera == cams[i]:
            continue
        shots.append(Shot(float(fight.times[k0]), cams[i]))
        starts.append(k0)
        names.append(_describe(cams[i]))
        kb = min(k1 + 5, n - 1)  # half a second after
        while kb < n - 1 and fight.protected(kb):
            kb += 1
        if fight.video_s - vid[kb] >= min_s and vid[kb] - vid[k0] >= min_s:
            shots.append(Shot(float(fight.times[kb]), fit))
            starts.append(kb)
            names.append(_describe(fit))
    return Plan(shots, math.nan, names)


def director_of(plan: Plan, tempo=None) -> Director:
    return Director(plan.shots, tempo)
