"""Options laid over a plan of cuts: blends where the change allows one, and
slow motion and a hold at the decisive moments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from flight_replay.scene.camera import Director, Shot, Tracks
from flight_replay.scene.direct.plan import NEAR_PASS_S, Fight
from flight_replay.scene.shotcheck import WIN_MARGIN_S, _video_gap, blend_rates

GAP_S = 0.5  # video seconds a blend leaves before the next change and the clip's end
EASE_S = 0.5  # flight seconds of easing into and out of slow motion
HOLD_EASE_S = 0.3  # video seconds of slowing to the hold and starting again


def slow_spans(fight: Fight) -> list[tuple[float, float]]:
    """The scoring intervals, merged where their eases would meet."""
    spans = sorted((a, b) for _, a, b in fight.scoring if b > a)
    out: list[list[float]] = []
    for a, b in spans:
        if out and a - out[-1][1] < 2 * EASE_S:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def moments(fight: Fight, slow: float = 1.0, hold: float = 0.0) -> tuple[list[dict], list[dict]]:
    """``[[tempo]]`` and ``[[hold]]`` tables (as dicts with the scene file's
    keys): each scoring interval played at ``slow`` (1: none), the win held
    for ``hold`` video seconds (0: none)."""
    tempos = []
    if slow != 1.0:
        tempos = [{"from": a, "to": b, "rate": slow, "ease": EASE_S} for a, b in slow_spans(fight)]
    holds = []
    if hold > 0 and fight.win is not None:
        holds = [{"at": fight.win[1], "hold": hold, "ease": HOLD_EASE_S}]
    return tempos, holds


def _fits(director: Director, fight: Fight, i: int) -> bool:
    """Shot ``i``'s blend ends well before the next change and the clip's
    end, and stays off the scoring, the passes and the win."""
    shots = director.shots
    tm = director.tempo
    a, b = shots[i].start, director.blend_end(i)
    nxt = shots[i + 1].start if i + 1 < len(shots) else fight.end
    if (tm.pace(nxt, "left") - tm.pace(b, "right")) / tm.speed < GAP_S:  # signed: past it fails
        return False
    if any(sa < b and sb > a for _, sa, sb in fight.scoring):
        return False
    if any(a - NEAR_PASS_S < p < b + NEAR_PASS_S for p in fight.passes):
        return False
    return not (fight.win is not None and _video_gap(director, a, b, fight.win[1]) <= WIN_MARGIN_S)


def add_blends(
    shots: Sequence[Shot], fight: Fight, tracks: Tracks, length: float, longest: float | None = None
) -> list[Shot]:
    """``shots`` with each change made a blend of ``length`` video seconds
    where it fits (``_fits``) and moves the camera within the shot check's
    limits; a blend too fast is lengthened up to ``longest`` (3 x ``length``)
    where that still fits, otherwise the change stays a cut."""
    longest = 3 * length if longest is None else longest
    out = list(shots)
    speed = fight.tempo.speed

    def tried(i: int, L: float) -> tuple[list[Shot], bool, float]:
        trial = out.copy()
        trial[i] = replace(out[i], blend=L, clock="video", keep=True)
        d = Director(trial, fight.tempo)
        if not _fits(d, fight, i):
            return trial, False, 0.0
        r = next(x for x in blend_rates(d, tracks, speed) if x.shot == i)
        return trial, not r.fast, r.suggest

    for i in range(1, len(out)):
        L = length
        trial, ok, suggest = tried(i, L)
        for _ in range(3):  # the rates are not quite in proportion to the length
            if ok or not L < suggest <= longest:
                break
            L = suggest
            trial, ok, suggest = tried(i, L)
        if ok:
            out = trial
    return out
