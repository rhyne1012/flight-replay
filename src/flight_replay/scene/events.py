"""Facts of a game, for planning its shots: `flight-replay scene events`.

Everything is measured with the overlay's own code (``overlay/measure.py``)
on its time grid, and scoring is the scene's one scoring timeline
(``scoring.py``, [scoring]), so the times here are the times at which the
overlay and the cones show the same things. Facts only: no shot is
suggested. Detection does not depend on how the overlay shows a quantity:
close passes use the length of the velocity, whatever [overlay.label] speed says.

Per aircraft: data span, height above the scene's ground and altitude,
speed, peak load factor, the turns (left, right, straight) and their
reversals. For the game's two aircraft: range (closest approach, crossings
of the zone's limits), scoring intervals, scoring time and the winner,
close passes, and who is behind whom; a pair that is never in the air together
has none of these, only ``together = false``. For more than two aircraft
the game is the chosen pair (``[scoring] pair``, ``--pair`` or the first
two) and the closest approach of every pair is listed too. The extent of the game is
the bounding box of all positions, metres from the scene's origin.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.frames import flight_poses
from flight_replay.scene.overlay.measure import KT_MS, Craft, Measures
from flight_replay.scene.scoring import ScoringTimeline

TURN_RATE_DEG_S = 5.0  # slower turns count as straight
TURN_SMOOTH_S = 1.0  # turn rate smoothed over this window
TURN_MIN_S = 0.5  # shorter turns or straight bits are joined to their neighbours
TIME_TOL_S = 1e-9  # a stretch this much shorter than the least is long enough (rounding)
BEHIND_NOSE_DEG = 60.0  # behind: the other within this of one's nose
BEHIND_MIN_S = 0.2  # shorter stretches are left out
CLOSE_PASS_WINDOW_S = 1.0  # a close pass is the least range within this either side
CLOSE_PASS_LOOKBACK_S = 3.0  # and the closing speed peaks within this before it
CLOSE_PASS_SPEED_SHARE = 0.5  # at least this share of the two speeds added


@dataclass(frozen=True)
class GameInput:
    """What the events need: a resolved scene (or an ACMI file read as one)."""

    keys: list[str]
    names: list[str]
    flights: list
    origin: tuple[float, float, float]
    duration: float
    scoring: ScoringTimeline  # the rule, the pair and who scores when
    path: str
    clip: tuple[float, float] | None = None
    interpolation: str = "smooth"  # poses between samples (scene/poses.py)
    speed: str = "auto"  # shown speed: ground, air or auto ([overlay.label] speed)


def from_scene(scene, pair: tuple[str, str] | None = None, clip: bool = True) -> GameInput:
    """The game of a resolved ``Scene``: its shown aircraft, its origin and
    ground, and its scoring timeline ([scoring]; ``pair`` asks for another
    pair)."""
    keys = [a.key for a in scene.aircraft]
    scoring = scene.scoring(pair)
    ov = scene.overlay_config
    return GameInput(
        keys, [a.name for a in scene.aircraft], [a.object.flight for a in scene.aircraft],
        scene.origin, scene.file.duration, scoring, str(scene.file.path),
        (scene.start, scene.end) if clip else None, scene.config.output.interpolation,
        ov.label.speed if ov is not None else "auto",
    )  # fmt: skip


# --- small helpers -------------------------------------------------------------------


def _r(x: float, nd: int = 2) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def runs(flags: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """Stretches where ``flags`` holds: (first time, first time after it, or
    the last time)."""
    flags = np.asarray(flags, bool)
    out = []
    edges = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0], strict=True):
        out.append((float(t[a]), float(t[b]) if b < len(t) else float(t[-1])))
    return out


def crossings(t: np.ndarray, values: np.ndarray, level: float) -> list[tuple[float, str]]:
    """Times where ``values`` passes ``level`` (linear between samples), and
    whether it goes "down" or "up" through it."""
    d = values - level
    out = []
    for k in range(len(d) - 1):
        a, b = d[k], d[k + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or (a > 0) == (b > 0):
            continue
        tc = t[k] + (t[k + 1] - t[k]) * (a / (a - b) if a != b else 0.0)
        out.append((float(tc), "down" if b <= 0 < a or b < a else "up"))
    return out


def _extreme(t: np.ndarray, v: np.ndarray, fn) -> dict | None:
    if not np.isfinite(v).any():
        return None
    k = int(fn(v))
    return {"value": _r(v[k]), "t": _r(t[k])}


def _step(t: np.ndarray) -> float:
    """The grid's usual step, the median of its steps: the times aircraft
    appear and are removed are added to the grid (``scoring.with_boundaries``),
    so the steps next to them are shorter. Infinite for fewer than two times."""
    return float(np.median(np.diff(t))) if len(t) >= 2 else np.inf


def _hann_mean(values: np.ndarray, n: int) -> np.ndarray:
    """Hann-weighted moving mean with ``n`` samples each side, NaN ignored
    (and kept: no value is made where there was none); as long as
    ``values``, however short."""
    if n <= 0:
        return values.copy()
    w = 0.5 + 0.5 * np.cos(np.pi * np.arange(-n, n + 1) / (n + 1))
    ok = np.isfinite(values)
    num = np.convolve(np.where(ok, values, 0.0), w, mode="full")[n : n + len(values)]
    den = np.convolve(ok.astype(float), w, mode="full")[n : n + len(values)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0), num / den, np.nan)


def _true_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b) where ``flags`` holds."""
    edges = np.diff(np.concatenate([[0], np.asarray(flags, bool).astype(int), [0]]))
    return list(zip(np.nonzero(edges == 1)[0].tolist(), np.nonzero(edges == -1)[0].tolist(),
                    strict=True))  # fmt: skip


def _join_short(states: np.ndarray, t: np.ndarray, min_s: float) -> np.ndarray:
    """Stretches of one state shorter than ``min_s`` take the state before
    them (the first one, the state after it)."""
    s = states.copy()
    step = _step(t)
    changed = True
    while changed:
        changed = False
        edges = [0, *list(np.nonzero(np.diff(s) != 0)[0] + 1), len(s)]
        for a, b in itertools.pairwise(edges):
            if t[b - 1] - t[a] + step < min_s - TIME_TOL_S and b - a < len(s):
                s[a:b] = s[a - 1] if a > 0 else s[b]
                changed = True
                break
    return s


# --- per aircraft --------------------------------------------------------------------


def turns(t: np.ndarray, vel: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Turn stretches (left, right, straight) from the track's turn rate, and
    the reversals (a turn followed by one the other way)."""
    moving = np.hypot(vel[:, 0], vel[:, 1]) > 1.0  # False where NaN
    heading = np.full(len(t), np.nan)
    rate = np.full(len(t), np.nan)
    # Each stretch of known heading on its own: a NaN would spoil the rest.
    for a, b in _true_runs(moving):
        heading[a:b] = np.unwrap(np.arctan2(vel[a:b, 1], vel[a:b, 0]))
        if b - a >= 2:
            rate[a:b] = np.degrees(np.gradient(heading[a:b], t[a:b]))
    rate = _hann_mean(rate, max(1, round(TURN_SMOOTH_S / 2 / _step(t))))
    state = np.where(rate > TURN_RATE_DEG_S, 1, np.where(rate < -TURN_RATE_DEG_S, -1, 0))
    state = np.where(np.isfinite(rate), state, 0)
    state = _join_short(state, t, TURN_MIN_S)
    names = {1: "right", -1: "left", 0: "straight"}
    out = []
    edges = [0, *list(np.nonzero(np.diff(state) != 0)[0] + 1), len(state)]
    for a, b in itertools.pairwise(edges):
        r = rate[a:b]
        out.append(
            {
                "turn": names[int(state[a])],
                "start": _r(t[a]),
                "end": _r(t[b] if b < len(t) else t[-1]),
                "mean_rate_deg_s": _r(np.nanmean(r) if np.isfinite(r).any() else np.nan, 1),
            }
        )
    reversals = []
    last = None
    for seg in out:
        if seg["turn"] == "straight":
            continue
        if last is not None and seg["turn"] != last:
            reversals.append({"t": seg["start"], "to": seg["turn"]})
        last = seg["turn"]
    return out, reversals


def _aircraft(m: Measures, i: int, key: str, name: str, flight, ground: float) -> dict:
    t = m.t
    have = np.isfinite(m.ned[i]).all(axis=1)
    lat_t = flight["lat"].t
    h = np.where(have, m.height[i], np.nan)
    amsl = np.where(have, -m.ned[i][:, 2], np.nan) + ground
    spd = np.where(have, m.speed[i], np.nan)
    segs, reversals = turns(t, np.where(have[:, None], m.vel[i], np.nan))
    hmin, hmax = _extreme(t, h, np.nanargmin), _extreme(t, h, np.nanargmax)
    return {
        "key": key,
        "name": name,
        "data": [_r(lat_t[0]), _r(lat_t[-1])],
        "height_above_ground_m": {"min": hmin, "max": hmax},
        "altitude_amsl_m": {
            "min": _r(float(np.nanmin(amsl)), 1) if np.isfinite(amsl).any() else None,
            "max": _r(float(np.nanmax(amsl)), 1) if np.isfinite(amsl).any() else None,
        },
        "speed_ms": {
            "min": _extreme(t, spd, np.nanargmin),
            "max": _extreme(t, spd, np.nanargmax),
        },
        "load_factor_g": {
            "max": _extreme(t, m.g[i], np.nanargmax),
            "min": _extreme(t, m.g[i], np.nanargmin),
        },
        "turns": segs,
        "sources": m.sources[i],
        "reversals": reversals,
    }


# --- the game ------------------------------------------------------------------------


def _game(m: Measures, keys: list[str]) -> dict:
    a, b = m.pair
    t = m.t
    rng = m.range
    rule = m.rule
    out: dict = {
        "aircraft": [keys[a], keys[b]],
        "rule": {
            "half_angle_deg": rule.half_angle_deg,
            "min_range_m": rule.min_range_m,
            "max_range_m": rule.max_range_m,
            "win_s": rule.win_s,
            "caps": rule.caps,
        },
        "score_source": m.score_source,
        "together": bool(np.isfinite(rng).any()),
    }
    tot = {keys[i]: _r(m.score[i][-1]) for i in (a, b)}
    if not out["together"]:  # never in the air at the same time: no range, no game
        out.update(closest=None, range_m=None, zone_limits=[], close_passes=[], behind=[])
        _scoring(out, m, keys, tot)
        return out
    k = int(np.nanargmin(rng))
    out |= {
        "closest": {"t": _r(t[k]), "range_m": _r(rng[k], 1)},
        "range_m": {
            "start": _r(rng[np.isfinite(rng)][0], 1),
            "max": _extreme(t, rng, np.nanargmax),
        },
        "zone_limits": [
            {
                "t": _r(tc),
                "range_m": level,
                "limit": name,
                "range": "falls below" if way == "down" else "rises above",
            }
            for name, level in (("min_range", rule.min_range_m), ("max_range", rule.max_range_m))
            for tc, way in crossings(t, rng, level)
        ],
    }
    out["zone_limits"].sort(key=lambda x: x["t"])
    _scoring(out, m, keys, tot)
    out["close_passes"] = _close_passes(m)
    behind = []
    for me, other in ((a, b), (b, a)):
        flags = (m.off[me] < BEHIND_NOSE_DEG) & (m.off[other] > 90.0)
        for t0, t1 in runs(flags, t):
            if t1 - t0 >= BEHIND_MIN_S:
                behind.append({"behind": keys[me], "of": keys[other], "start": _r(t0),
                               "end": _r(t1), "seconds": _r(t1 - t0)})  # fmt: skip
    out["behind"] = sorted(behind, key=lambda x: x["start"])
    return out


def _scoring(out: dict, m: Measures, keys: list[str], tot: dict) -> None:
    """Scoring intervals, scoring time and the winner, from the timeline."""
    scoring = []
    for i in m.pair:
        for t0, t1 in runs(m.scoring[i], m.t):
            scoring.append({"aircraft": keys[i], "start": _r(t0), "end": _r(t1),
                            "seconds": _r(t1 - t0)})  # fmt: skip
    out["scoring"] = sorted(scoring, key=lambda x: x["start"])
    out["scoring_time_s"] = tot
    w = m.timeline.winner()
    out["winner"] = {"aircraft": keys[w[0]], "t": _r(w[1])} if w else None


def _close_passes(m: Measures) -> list[dict]:
    """Range minima where the two closed on each other fast: each a least
    range within ``CLOSE_PASS_WINDOW_S`` either side, with a closing speed peak in the
    ``CLOSE_PASS_LOOKBACK_S`` before it of at least ``CLOSE_PASS_SPEED_SHARE`` of the
    two speeds added (head on: closing speed = both speeds). The speeds are the
    lengths of the velocities, as the closing speed is, whatever speed is shown."""
    a, b = m.pair
    t, rng = m.t, m.range
    dt = m.grid_s
    w = max(1, round(CLOSE_PASS_WINDOW_S / dt))
    back = max(1, round(CLOSE_PASS_LOOKBACK_S / dt))
    out = []
    finite = np.where(np.isfinite(rng), rng, np.inf)
    for k in range(1, len(t) - 1):
        lo, hi = max(0, k - w), min(len(t), k + w + 1)
        if not np.isfinite(rng[k]) or finite[k] > finite[lo:hi].min() or finite[k] == finite[k - 1]:
            continue
        if k - w < 0 or k + w >= len(t):  # a minimum at an end of the data is no pass
            continue
        j0 = max(0, k - back)
        window = m.closing[j0 : k + 1]
        if not np.isfinite(window).any():
            continue
        j = j0 + int(np.nanargmax(window))
        speeds = m.space_speed[a][j] + m.space_speed[b][j]
        if not speeds > 0 or m.closing[j] < CLOSE_PASS_SPEED_SHARE * speeds:
            continue
        out.append(
            {
                "t": _r(t[k]),
                "range_m": _r(rng[k], 1),
                "closing_peak_ms": _r(m.closing[j], 1),
                "closing_peak_t": _r(t[j]),
            }
        )
    return out


# --- all of it -----------------------------------------------------------------------


def game_events(f: GameInput) -> dict:
    """Every fact of the game as a plain dict (JSON-ready)."""
    crafts = [
        Craft(k, fl, lambda times, fl=fl: flight_poses(fl, times, f.origin, f.interpolation))
        for k, fl in zip(f.keys, f.flights, strict=True)
    ]
    m = Measures(crafts, f.duration, speed=f.speed, scoring=f.scoring)
    ground = f.origin[2]
    out: dict = {
        "file": f.path,
        "duration_s": _r(f.duration),
        "clip": [_r(f.clip[0]), _r(f.clip[1])] if f.clip else None,
        "grid_s": m.grid_s,
        "aircraft": [
            _aircraft(m, i, k, n, fl, ground)
            for i, (k, n, fl) in enumerate(zip(f.keys, f.names, f.flights, strict=True))
        ],
    }
    p = m.ned[np.isfinite(m.ned).all(axis=-1)]
    if len(p):
        lo, hi = p.min(axis=0), p.max(axis=0)
        out["extent_m"] = {
            "north": [_r(lo[0], 1), _r(hi[0], 1)],
            "east": [_r(lo[1], 1), _r(hi[1], 1)],
            "height": [_r(-hi[2], 1), _r(-lo[2], 1)],
            "size": [_r(hi[0] - lo[0], 1), _r(hi[1] - lo[1], 1), _r(hi[2] - lo[2], 1)],
            "diagonal": _r(float(np.linalg.norm(hi - lo)), 1),
        }
    out["game"] = _game(m, f.keys) if m.pair is not None else None
    if len(f.keys) > 2:
        pairs = []
        for i, j in itertools.combinations(range(len(f.keys)), 2):
            d = np.linalg.norm(m.ned[i] - m.ned[j], axis=-1)
            if np.isfinite(d).any():
                k = int(np.nanargmin(d))
                pairs.append({"aircraft": [f.keys[i], f.keys[j]], "closest_t": _r(m.t[k]),
                              "closest_range_m": _r(d[k], 1)})  # fmt: skip
        out["pairs"] = pairs
    return out


# --- as text -------------------------------------------------------------------------


def _at(x: dict | None, unit: str = "", nd: int = 1, scale: float = 1.0) -> str:
    if not x:
        return "--"
    return f"{x['value'] * scale:.{nd}f}{unit} at {x['t']:.2f} s"


def _span(a, b) -> str:
    return f"{a:6.2f} - {b:6.2f} s"


def events_text(ev: dict) -> str:
    """The facts as aligned text, one block per subject."""
    names = {a["key"]: a["name"] for a in ev["aircraft"]}

    def who(k: str) -> str:
        return f"{k} ({names[k]})" if names.get(k) not in (None, k) else k

    lines = [f"file      {ev['file']}: {ev['duration_s']:.2f} s"]
    if ev.get("clip"):
        lines.append(f"clip      {ev['clip'][0]:.2f} - {ev['clip'][1]:.2f} s")
    if "extent_m" in ev:
        e = ev["extent_m"]
        lines.append(
            f"extent    north {e['north'][0]:.0f} to {e['north'][1]:.0f} m, east {e['east'][0]:.0f}"
            f" to {e['east'][1]:.0f} m, height {e['height'][0]:.0f} to {e['height'][1]:.0f} m "
            f"above ground: {e['size'][0]:.0f} x {e['size'][1]:.0f} x {e['size'][2]:.0f} m, "
            f"diagonal {e['diagonal']:.0f} m"
        )
    for a in ev["aircraft"]:
        lines.append(f"aircraft  {who(a['key'])}: data {a['data'][0]:.2f} - {a['data'][1]:.2f} s")
        h, alt = a["height_above_ground_m"], a["altitude_amsl_m"]
        lines.append(
            f"  height    {_at(h['min'], ' m')} to {_at(h['max'], ' m')} above ground "
            f"({alt['min']:.0f} to {alt['max']:.0f} m AMSL)"
            if h["min"]
            else "  height    --"
        )
        sp = a["speed_ms"]
        kt = 1 / KT_MS
        lines.append(
            f"  speed     {_at(sp['min'], ' m/s')} to {_at(sp['max'], ' m/s')}"
            + (f" ({sp['min']['value'] * kt:.0f} to {sp['max']['value'] * kt:.0f} kt)"
               if sp["min"] else "")
        )  # fmt: skip
        g = a["load_factor_g"]
        lines.append(f"  load      peak {_at(g['max'], ' G')}, least {_at(g['min'], ' G')}")
        src = a.get("sources") or {}
        lines.append("  sources   " + "; ".join(f"{k}: {v}" for k, v in src.items()))
        segs = ", ".join(
            f"{s['turn']} {s['start']:.1f}-{s['end']:.1f}"
            + (f" ({s['mean_rate_deg_s']:+.0f} deg/s)" if s["turn"] != "straight" else "")
            for s in a["turns"]
        )
        lines.append(f"  turns     {segs}")
        rev = ", ".join(f"{r['t']:.2f} s to {r['to']}" for r in a["reversals"]) or "none"
        lines.append(f"  reversals {rev}")
    d = ev.get("game")
    if d:
        a, b = d["aircraft"]
        r = d["rule"]
        lines.append(
            f"game      {who(a)} vs {who(b)}; zone {r['half_angle_deg']:g} deg off the nose, "
            f"{r['min_range_m']:g} to {r['max_range_m']:g} m; win at {r['win_s']:g} s of "
            f"scoring; scoring from {d['score_source']}"
        )
        if d["together"]:
            mx, c = d["range_m"]["max"], d["closest"]
            lines.append(
                f"  range     starts {d['range_m']['start']:.0f} m, closest {c['range_m']:.1f} m "
                f"at {c['t']:.2f} s, largest {_at(mx, ' m', 0)}"
            )
        else:
            lines.append("  range     --: never in the air at the same time")
        for z in d["zone_limits"]:
            lines.append(f"  limit     {z['t']:6.2f} s  range {z['range']} {z['range_m']:g} m")
        for s in d["scoring"]:
            lines.append(
                f"  scoring   {_span(s['start'], s['end'])}  {who(s['aircraft'])} scores "
                f"({s['seconds']:.2f} s)"
            )
        tot = ", ".join(f"{who(k)} {v:.2f} s" for k, v in d["scoring_time_s"].items())
        lines.append(f"  total     {tot}")
        w = d["winner"]
        lines.append(
            f"  winner    {who(w['aircraft'])} at {w['t']:.2f} s" if w else "  winner    none"
        )
        for mg in d["close_passes"]:
            lines.append(
                f"  pass      {mg['t']:6.2f} s  range {mg['range_m']:.1f} m, closing speed up to "
                f"{mg['closing_peak_ms']:.0f} m/s at {mg['closing_peak_t']:.2f} s"
            )
        if not d["close_passes"]:
            lines.append("  pass      none")
        for bh in d["behind"]:
            lines.append(
                f"  behind    {_span(bh['start'], bh['end'])}  {who(bh['behind'])} behind "
                f"{who(bh['of'])} ({bh['seconds']:.2f} s)"
            )
        if not d["behind"]:
            lines.append("  behind    nobody")
    for p in ev.get("pairs") or []:
        x, y = p["aircraft"]
        lines.append(
            f"pair      {who(x)} - {who(y)}: closest {p['closest_range_m']:.1f} m at "
            f"{p['closest_t']:.2f} s"
        )
    return "\n".join(lines)


def describe_limits() -> str:
    """The thresholds the events use, for the command's help."""
    return (
        f"turns: rate above {TURN_RATE_DEG_S:g} deg/s smoothed over {TURN_SMOOTH_S:g} s, "
        f"stretches under {TURN_MIN_S:g} s joined; behind: the other within "
        f"{BEHIND_NOSE_DEG:g} deg of the nose and oneself behind its wing line, at least "
        f"{BEHIND_MIN_S:g} s; close pass: least range within {CLOSE_PASS_WINDOW_S:g} s either "
        f"side with closing speed of at least {CLOSE_PASS_SPEED_SHARE:.0%} of both speeds in the "
        f"{CLOSE_PASS_LOOKBACK_S:g} s before"
    )
