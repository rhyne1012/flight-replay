"""What a viewer sees of the aircraft in a camera plan, measured in the picture.

Geometry only, no GPU: each aircraft is its drawn bounding sphere, as the
cameras and ``scene check`` see it. The measures do not depend on which
aircraft a camera mode frames: the aircraft that must be seen are given
(``required``), by default every aircraft that has data at the time, so a
chase that loses the opponent counts as losing it.

Per sample (``Seen``): where each aircraft is in the picture, its drawn
size, whether its centre is in the picture, whether it is whole in the
picture, whether it reaches under a cockpit picture, and whether the two
aircraft's drawn spheres overlap. Between samples of the same shot: how
fast the view turns and the eye moves, and how fast an aircraft's drawn
size changes (zoom pumping). Over a clip (``Report``): the shares of time
and the longest runs of each problem, the peaks of the rates, and the
edits: number of shots, shortest shot, changes during a scoring interval,
and side flips (the left/right order of the two aircraft on screen
reversed across a cut).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from flight_replay.scene.camera import Director, Tracks, View, _orientation

TINY_PX = 4.0  # drawn size (bounding sphere's diameter) below which an aircraft is lost
SIDE_DX = 0.1  # least left/right distance (picture widths / 2) for an order on screen


@dataclass
class Seen:
    """The aircraft in a series of views, one row per sample.

    ``xy`` (N, A, 2) picture coordinates (-1..1, y up), ``depth`` (N, A)
    metres along the line of sight, ``size`` (N, A) drawn diameter in
    pixels (0 behind the camera), ``inside`` centre in the picture and in
    front, ``whole`` the drawn sphere wholly in the picture, ``under``
    reaching under a cockpit picture, ``zone`` reaching into one of the
    overlay's zones (title, clock, strip, pictures), ``overlap`` (N,) any two
    aircraft's drawn spheres overlapping on screen.
    """

    xy: np.ndarray
    depth: np.ndarray
    size: np.ndarray
    inside: np.ndarray
    whole: np.ndarray
    under: np.ndarray
    zone: np.ndarray
    overlap: np.ndarray


def see(
    views: Sequence[View],
    points: np.ndarray,
    radius: np.ndarray,
    size: tuple[int, int],
    boxes: Sequence[tuple[float, float, float, float]] = (),
    zones: Sequence[tuple[float, float, float, float]] = (),
) -> Seen:
    """The aircraft at ``points`` (A, N, 3) NED, of drawn radius ``radius``
    (A,) metres, in the ``views`` (N), in a frame of ``size`` pixels with
    cockpit pictures at ``boxes`` and the overlay's zones at ``zones`` (device
    units, y up)."""
    w, h = size
    aspect = w / h
    a, n = points.shape[0], len(views)
    xy = np.full((n, a, 2), np.nan)
    depth = np.full((n, a), np.nan)
    tan = np.empty(n)
    for k, v in enumerate(views):
        p, z = v.project(points[:, k], aspect)
        xy[k], depth[k] = p, z
        tan[k] = math.tan(math.radians(v.fov) / 2)
    front = depth > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ry = np.where(front, radius[None] / (depth * tan[:, None]), 0.0)  # device units, up
    ry = np.nan_to_num(ry)
    rx = ry / aspect
    x, y = xy[..., 0], xy[..., 1]
    ok = front & np.isfinite(x) & np.isfinite(y)
    inside = ok & (np.abs(x) <= 1) & (np.abs(y) <= 1)
    whole = ok & (np.abs(x) + rx <= 1) & (np.abs(y) + ry <= 1)

    def reaching(bs) -> np.ndarray:
        out = np.zeros((n, a), bool)
        for b in bs:
            out |= ok & (x + rx > b[0]) & (x - rx < b[2]) & (y + ry > b[1]) & (y - ry < b[3])
        return out

    under, zone = reaching(boxes), reaching(zones)
    px = np.stack([x * w / 2, y * h / 2], axis=-1)  # pixels from the centre
    rpx = ry * h / 2
    overlap = np.zeros(n, bool)
    for i in range(a):
        for j in range(i + 1, a):
            d = np.linalg.norm(px[:, i] - px[:, j], axis=-1)
            both = ok[:, i] & ok[:, j]
            overlap |= both & (d < rpx[:, i] + rpx[:, j])
    return Seen(xy, depth, 2 * rpx, inside, whole, under, zone, overlap)


def turn_deg(a: View, b: View) -> float:
    """Rotation between two camera orientations, degrees."""
    m = _orientation(a).T @ _orientation(b)
    return math.degrees(math.acos(float(np.clip((np.trace(m) - 1) / 2, -1.0, 1.0))))


def rates(views: Sequence[View], seen: Seen, dt: float, cuts: np.ndarray):
    """Per step between samples k-1 and k (row 0 is 0): view turn in degrees
    per second, eye speed in viewing distances per second, and the fastest
    change of an aircraft's drawn size (|d ln size / dt|, per second, of
    aircraft drawn larger than ``TINY_PX`` at both samples). ``dt`` is the
    video seconds between samples; steps across a cut (``cuts[k]``) are 0."""
    n = len(views)
    turn, eye, zoom = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(1, n):
        if cuts[k]:
            continue
        a, b = views[k - 1], views[k]
        turn[k] = turn_deg(a, b) / dt
        dist = max(float(np.linalg.norm(a.target - a.eye)), 1e-6)
        eye[k] = float(np.linalg.norm(b.eye - a.eye)) / dist / dt
        s0, s1 = seen.size[k - 1], seen.size[k]
        big = (s0 > TINY_PX) & (s1 > TINY_PX)
        if big.any():
            zoom[k] = float(np.max(np.abs(np.log(s1[big] / s0[big])))) / dt
    return turn, eye, zoom


def longest(flags: np.ndarray) -> int:
    """Length of the longest run of True."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


@dataclass
class Report:
    """A camera plan measured over a clip. Shares are of the video's time in
    which the aircraft concerned must be seen; ``*_s`` are video seconds."""

    video_s: float
    shots: int
    shortest_shot_s: float
    out: float  # share of time some required aircraft's centre is out of the picture
    out_longest_s: float
    cut_off: float  # share of time some required aircraft is partly out of the picture
    under: float  # share of time some required aircraft reaches under a cockpit picture
    zone: float  # share of time some required aircraft reaches into an overlay zone
    tiny: float  # share of time some required aircraft is drawn under TINY_PX
    small: float  # share of time some required aircraft is drawn under ``small_px``
    size_median_px: float  # median drawn size of the smaller required aircraft
    overlap: float  # share of time the aircraft overlap on screen
    scoring_seen: float  # share of scoring time with both aircraft wholly in the picture
    turn_peak: float  # fastest view turn within a shot, degrees per video second
    turn_p95: float
    eye_peak: float  # fastest eye move within a shot, viewing distances per video second
    zoom_peak: float  # fastest change of a drawn size within a shot, per video second
    changes_in_scoring: int
    side_flips: int  # cuts across which the two aircraft swap sides on screen
    blend_share: float  # share of the video spent blending
    notes: list[str] = field(default_factory=list)

    def line(self) -> str:
        return (
            f"shots {self.shots} (shortest {self.shortest_shot_s:.1f} s), out {self.out:.0%} "
            f"(longest {self.out_longest_s:.1f} s), cut off {self.cut_off:.0%}, "
            f"under {self.under:.0%}, in a zone {self.zone:.0%}, tiny {self.tiny:.0%}, "
            f"small {self.small:.0%} "
            f"(median {self.size_median_px:.0f} px), overlap {self.overlap:.0%}, "
            f"scoring seen {self.scoring_seen:.0%}, turn {self.turn_peak:.0f} deg/s "
            f"(95% {self.turn_p95:.0f}), eye {self.eye_peak:.1f}/s, zoom {self.zoom_peak:.1f}/s, "
            f"changes in scoring {self.changes_in_scoring}, side flips {self.side_flips}, "
            f"blending {self.blend_share:.0%}"
        )


def runs_mask(times: np.ndarray, spans: Sequence[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(len(times), bool)
    for a, b in spans:
        m |= (times >= a) & (times <= b)
    return m


def required_default(tracks: Tracks, times: np.ndarray) -> np.ndarray:
    """(N, A): every aircraft must be seen while it has data."""
    out = np.zeros((len(times), len(tracks.subjects)), bool)
    for j, s in enumerate(tracks.subjects):
        out[:, j] = (times >= s.span[0]) & (times <= s.span[1])
    return out


def measure(
    director: Director,
    tracks: Tracks,
    size: tuple[int, int],
    paces: np.ndarray,
    fps: float,
    scoring: Sequence[tuple[float, float]] = (),
    required: np.ndarray | None = None,
    small_px: float = 12.0,
    zones: Sequence[tuple[float, float, float, float]] = (),
) -> Report:
    """Measure ``director``'s views at the frames ``paces`` (video ``fps``).
    ``scoring`` are the flight-time intervals in which someone scores;
    ``required`` (N, A) which aircraft must be seen at each frame (default:
    each while it has data)."""
    tm = director.tempo
    times = np.array([float(tm.flight(p)) for p in paces])
    views = [director.view_pace(float(p), tracks) for p in paces]
    idx = list(range(len(tracks.subjects)))
    req = required_default(tracks, times) if required is None else required
    points = tracks.positions(idx, times)
    points[~req.T] = np.nan  # an aircraft without data is not seen (the cameras hold it)
    boxes = tracks.keepout.boxes if tracks.keepout is not None else ()
    seen = see(views, points, tracks.radius, size, boxes, zones)
    n = len(paces)
    dt = 1.0 / fps
    active = np.array([director.active(float(t)) for t in times])
    blending = np.array([director.blending(float(t), float(p)) is not None
                         for t, p in zip(times, paces, strict=True)])  # fmt: skip
    change = np.zeros(n, bool)
    change[1:] = active[1:] != active[:-1]
    cuts = change & np.array([director.shots[i].blend <= 0 for i in active])
    turn, eye, zoom = rates(views, seen, dt, cuts)

    def share(flags: np.ndarray) -> float:
        return float(flags.mean()) if n else 0.0

    out = (req & ~seen.inside).any(axis=1)
    cut_off = (req & ~seen.whole).any(axis=1)
    under = (req & seen.under).any(axis=1)
    zone = (req & seen.zone).any(axis=1)
    sizes = np.where(req, seen.size, np.inf)
    smaller = sizes.min(axis=1)
    smaller = np.where(np.isfinite(smaller), smaller, np.nan)
    tiny = smaller < TINY_PX
    small = smaller < small_px
    scoring_mask = runs_mask(times, scoring)
    both = (seen.whole | ~req).all(axis=1)
    scoring_seen = float(both[scoring_mask].mean()) if scoring_mask.any() else 1.0
    starts = [0, *np.flatnonzero(change).tolist(), n]
    lengths = [(b - a) * dt for a, b in itertools.pairwise(starts) if b > a]
    changes_in_scoring = int((change & scoring_mask).sum())
    flips = 0
    if len(idx) >= 2:
        for k in np.flatnonzero(cuts):
            if k == 0:
                continue
            before = seen.xy[k - 1, 0, 0] - seen.xy[k - 1, 1, 0]
            after = seen.xy[k, 0, 0] - seen.xy[k, 1, 0]
            visible = seen.inside[k - 1, :2].all() and seen.inside[k, :2].all()
            if visible and abs(before) > SIDE_DX and abs(after) > SIDE_DX and before * after < 0:
                flips += 1
    return Report(
        video_s=n * dt,
        shots=len(lengths),
        shortest_shot_s=min(lengths) if lengths else 0.0,
        out=share(out),
        out_longest_s=longest(out) * dt,
        cut_off=share(cut_off),
        under=share(under),
        zone=share(zone),
        tiny=share(tiny),
        small=share(small),
        size_median_px=float(np.nanmedian(smaller)) if np.isfinite(smaller).any() else 0.0,
        overlap=share(seen.overlap),
        scoring_seen=scoring_seen,
        turn_peak=float(turn.max()) if n else 0.0,
        turn_p95=float(np.percentile(turn, 95)) if n else 0.0,
        eye_peak=float(eye.max()) if n else 0.0,
        zoom_peak=float(zoom.max()) if n else 0.0,
        changes_in_scoring=changes_in_scoring,
        side_flips=flips,
        blend_share=share(blending),
    )
