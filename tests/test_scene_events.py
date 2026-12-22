"""`flight-replay scene events`: facts of a game against hand-built tracks.

The tracks are written as ACMI text from local metres (on the scene's
sphere, as simulators do), so every expected time and range is worked out
by hand from straight lines and circles. No GPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.config import Overrides, load_scene
from flight_replay.scene.events import crossings, events_text, from_scene, game_events, runs, turns
from flight_replay.scene.frames import EARTH_RADIUS_M

LAT0, LON0 = 10.0, 20.0
RATE_HZ = 20

runner = CliRunner()


def write_track_acmi(path: Path, tracks: dict[str, callable], seconds: float) -> Path:
    """``tracks`` maps an ACMI id to ``t -> (north, east, height, heading_deg)``
    or ``(..., roll_deg)``."""
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        f"0,ReferenceLongitude={LON0}",
        f"0,ReferenceLatitude={LAT0}",
    ]
    names = {k: chr(ord("A") + i) for i, k in enumerate(tracks)}
    for i in range(round(seconds * RATE_HZ) + 1):
        t = i / RATE_HZ
        lines.append(f"#{t:.3f}")
        for key, f in tracks.items():
            n, e, h, hdg, *roll = f(t)
            lat = math.degrees(n / EARTH_RADIUS_M)
            lon = math.degrees(e / (EARTH_RADIUS_M * math.cos(math.radians(LAT0))))
            extra = f",Name={names[key]}" if i == 0 else ""
            bank = roll[0] if roll else 0.0
            lines.append(f"{key},T={lon:.9f}|{lat:.9f}|{h:.3f}|{bank:.4f}|0|{hdg:.4f}{extra}")
    path.write_text("\n".join(lines) + "\n")
    return path


def head_on(t):
    """A: north from -200 m at 20 m/s; B: south from +200 m, 3 m east. They
    pass at 10 s, 3 m apart, closing at 40 m/s."""
    return {"101": (-200 + 20 * t, 0.0, 100.0, 0.0), "102": (200 - 20 * t, 3.0, 100.0, 180.0)}


def _game(tmp_path, tracks, seconds, name="f.acmi"):
    acmi = write_track_acmi(tmp_path / name, tracks, seconds)
    return game_events(from_scene(load_scene(None, Overrides(input=acmi)), clip=False))


@pytest.fixture
def head_on_events(tmp_path):
    tracks = {k: (lambda t, k=k: head_on(t)[k]) for k in ("101", "102")}
    return _game(tmp_path, tracks, 20.0)


def test_head_on_range_close_pass_and_zone_limits(head_on_events):
    ev = head_on_events
    d = ev["game"]
    assert d["closest"]["t"] == pytest.approx(10.0, abs=0.05)
    assert d["closest"]["range_m"] == pytest.approx(3.0, abs=0.1)
    # range^2 = (400 - 40 t)^2 + 9 crosses 40 m and 20 m on each side of the pass
    expect = []
    for level in (40.0, 20.0):
        dn = math.sqrt(level**2 - 9)
        expect += [(10 - dn / 40, level, "falls below"), (10 + dn / 40, level, "rises above")]
    got = [(z["t"], z["range_m"], z["range"]) for z in d["zone_limits"]]
    assert len(got) == 4
    for (t, level, way), (gt, gl, gw) in zip(sorted(expect), got, strict=True):
        assert gt == pytest.approx(t, abs=0.01) and gl == level and gw == way
    (near,) = d["close_passes"]
    assert near["t"] == pytest.approx(10.0, abs=0.05)
    assert near["closing_peak_ms"] == pytest.approx(40.0, abs=0.5)
    assert d["behind"] == []


def test_head_on_scoring_is_computed_from_the_rule(head_on_events):
    d = head_on_events["game"]
    assert d["score_source"] == "computed"
    # in the zone while range <= 40 (dn >= 39.89 m) and the 3 m offset is within
    # 10 deg (dn > 17.01 m) and range >= 20 (dn >= 19.77 m): 9.003 s to 9.506 s
    starts = {s["aircraft"]: s for s in d["scoring"]}
    assert set(starts) == {"101", "102"}
    for s in starts.values():
        assert s["start"] == pytest.approx(9.003, abs=0.05)
        assert s["end"] == pytest.approx(9.506, abs=0.05)
    for v in d["scoring_time_s"].values():
        assert v == pytest.approx(0.5, abs=0.06)
    assert d["winner"] is None


def test_head_on_aircraft_and_extent(head_on_events):
    ev = head_on_events
    a = ev["aircraft"][0]
    assert a["key"] == "101" and a["name"] == "A"
    assert a["data"] == [0.0, 20.0]
    assert a["height_above_ground_m"]["min"]["value"] == pytest.approx(100.0, abs=0.01)
    # the file's velocity is measured on the ellipsoid, the positions on the
    # scene's sphere: 0.5 % apart
    assert a["speed_ms"]["max"]["value"] == pytest.approx(20.0, rel=0.006)
    assert a["load_factor_g"]["max"]["value"] == pytest.approx(1.0, abs=0.01)
    assert [s["turn"] for s in a["turns"]] == ["straight"]
    e = ev["extent_m"]
    assert e["north"] == pytest.approx([-200.0, 200.0], abs=0.1)
    assert e["east"] == pytest.approx([0.0, 3.0], abs=0.01)
    assert e["height"] == pytest.approx([100.0, 100.0], abs=0.01)
    text = events_text(ev)
    for part in ("closest 3.0 m at 10.00 s", "pass", "range falls below 40 m", "winner    none"):
        assert part in text, part
    assert "sources   speed: ground speed from the velocity channels; height: computed" in text


def test_tail_chase_winner_and_behind(tmp_path):
    """A 30 m behind B, both north at 20 m/s: A scores from the start and wins at 1 s."""
    tracks = {
        "101": lambda t: (20 * t, 0.0, 100.0, 0.0),
        "102": lambda t: (30 + 20 * t, 0.0, 100.0, 0.0),
    }
    d = _game(tmp_path, tracks, 5.0)["game"]
    assert d["scoring"] == [{"aircraft": "101", "start": 0.0, "end": 5.0, "seconds": 5.0}]
    assert d["winner"] == {"aircraft": "101", "t": pytest.approx(1.0, abs=0.06)}
    (b,) = d["behind"]
    assert (b["behind"], b["of"], b["start"], b["end"]) == ("101", "102", 0.0, 5.0)
    assert d["close_passes"] == [] and d["zone_limits"] == []


def test_turns_and_reversal_single_aircraft(tmp_path):
    """One aircraft: a right half circle, then a left half circle (an S):
    turns right, then left from pi r / v seconds; no game."""
    r, v = 100.0, 20.0
    half = math.pi * r / v  # 15.7 s
    bank = math.degrees(math.atan(v * v / r / 9.80665))

    def s_turn(t):
        if t <= half:
            a = v * t / r  # clockwise from above, centre 100 m east
            return (r * math.sin(a), r - r * math.cos(a), 100.0, math.degrees(a), bank)
        a = v * (t - half) / r  # counter-clockwise, centre 300 m east
        return (-r * math.sin(a), 3 * r - r * math.cos(a), 100.0, 180 - math.degrees(a), -bank)

    ev = _game(tmp_path, {"101": s_turn}, 2 * half)
    assert ev["game"] is None and "pairs" not in ev
    (a,) = ev["aircraft"]
    assert [s["turn"] for s in a["turns"]] == ["right", "left"]
    assert a["turns"][0]["mean_rate_deg_s"] == pytest.approx(math.degrees(v / r), abs=1.0)
    (rev,) = a["reversals"]
    assert rev["to"] == "left" and rev["t"] == pytest.approx(half, abs=0.3)
    # a level turn at 20 m/s on 100 m: sqrt(1 + (v^2 / r g)^2) G
    g = math.hypot(1.0, v * v / r / 9.80665)
    assert a["load_factor_g"]["max"]["value"] == pytest.approx(g, abs=0.03)
    assert "game" not in events_text(ev)


def test_three_aircraft_pairs(tmp_path):
    tracks = {
        "101": lambda t: (20 * t, 0.0, 100.0, 0.0),
        "102": lambda t: (100 + 20 * t, 0.0, 100.0, 0.0),
        "103": lambda t: (50.0, 300 - 20 * t, 100.0, 270.0),
    }
    acmi = write_track_acmi(tmp_path / "three.acmi", tracks, 10.0)
    scene = load_scene(None, Overrides(input=acmi))
    ev = game_events(from_scene(scene, ("101", "103"), clip=False))
    assert ev["game"]["aircraft"] == ["101", "103"]
    pairs = {tuple(p["aircraft"]): p for p in ev["pairs"]}
    assert set(pairs) == {("101", "102"), ("101", "103"), ("102", "103")}
    assert pairs[("101", "102")]["closest_range_m"] == pytest.approx(100.0, abs=0.1)
    with pytest.raises(ValueError, match="no aircraft 104"):
        from_scene(scene, ("101", "104"))


def test_helpers():
    t = np.arange(6.0)
    assert runs(np.array([0, 1, 1, 0, 1, 1], bool), t) == [(1.0, 3.0), (4.0, 5.0)]
    assert crossings(t, np.array([5, 3, 1, 3, 5, 5.0]), 2.0) == [(1.5, "down"), (2.5, "up")]
    straight, rev = turns(np.arange(0, 5, 0.05), np.tile([10.0, 0.0, 0.0], (100, 1)))
    assert [s["turn"] for s in straight] == ["straight"] and rev == []


def test_cli_scene_events(tmp_path):
    tracks = {k: (lambda t, k=k: head_on(t)[k]) for k in ("101", "102")}
    acmi = write_track_acmi(tmp_path / "game.acmi", tracks, 20.0)
    r = runner.invoke(app, ["scene", "events", str(acmi)])
    assert r.exit_code == 0, r.output
    assert "closest 3.0 m at 10.00 s" in r.output
    r = runner.invoke(app, ["scene", "events", str(acmi), "--json"])
    assert r.exit_code == 0
    assert json.loads(r.output)["game"]["closest"]["t"] == pytest.approx(10.0, abs=0.05)
    scene = tmp_path / "s.toml"
    scene.write_text('input = "game.acmi"\n[output]\nfrom = 5\nto = 15\n[overlay.scoring]\n'
                     "max_range = 30\n")  # fmt: skip
    r = runner.invoke(app, ["scene", "events", str(scene)])
    assert r.exit_code == 0, r.output
    assert "clip      5.00 - 15.00 s" in r.output and "20 to 30 m" in r.output
    r = runner.invoke(app, ["scene", "check", str(scene)])
    assert r.exit_code == 0, r.output
    assert "motion    smooth between samples (" in r.output
    assert "readouts  (where" in r.output and "g: computed from the trajectory" in r.output
    r = runner.invoke(app, ["scene", "events", str(acmi), "--pair", "101"])
    assert r.exit_code == 2 and "--pair needs two" in r.output
    r = runner.invoke(app, ["scene", "events", str(acmi), "--pair", "101,101"])
    assert r.exit_code == 2 and "two different" in r.output, r.output


def test_worked_example_of_directing(tmp_path):
    """The synthetic pursuit game of docs/DIRECTING.md has the facts the guide quotes,
    and its scene files parse."""
    import runpy
    import tomllib

    from flight_replay.scene.config import parse_scene

    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "make_pursuit_acmi.py"))
    acmi = script["write"](tmp_path / "game.acmi")
    d = game_events(from_scene(load_scene(None, Overrides(input=acmi)), clip=False))["game"]
    assert d["winner"] == {"aircraft": "101", "t": pytest.approx(18.85, abs=0.06)}
    assert [m["t"] for m in d["close_passes"]] == pytest.approx([5.2, 11.3], abs=0.06)
    doc = (Path(__file__).parents[1] / "docs" / "DIRECTING.md").read_text()
    blocks = [b.split("```", 1)[0] for b in doc.split("```toml")[1:]]
    assert len(blocks) == 3
    first = parse_scene(tomllib.loads(blocks[0]))
    assert [s.camera for s in first.shot] == ["fit", "chase"]
    second = parse_scene({"shot": [{"camera": "fit"}, *tomllib.loads(blocks[1])["shot"]]})
    assert second.shot[1].blend == 4.6 and second.shot[1].mode.bearing == -30
    # the tempo section's addition to the same scene: the range and the hold
    third = parse_scene({**tomllib.loads(blocks[0]), **tomllib.loads(blocks[2])})
    assert third.tempo[0].rate == 0.25 and third.hold[0].at == pytest.approx(d["winner"]["t"])


# --- short, late and disjoint recordings --------------------------------------------


def test_a_short_recording(tmp_path):
    """0.2 s: fewer samples than the turn smoothing window."""
    tracks = {"101": lambda t: (20 * t, 0.0, 100.0, 0.0),
              "102": lambda t: (30 + 20 * t, 0.0, 100.0, 0.0)}  # fmt: skip
    ev = _game(tmp_path, tracks, 0.2)
    assert ev["duration_s"] == 0.2
    assert [s["turn"] for s in ev["aircraft"][0]["turns"]] == ["straight"]
    assert ev["game"]["scoring_time_s"]["101"] == pytest.approx(0.2, abs=1e-6)
    assert "winner    none" in events_text(ev)


def _write_disjoint(path: Path) -> Path:
    """A from 0 to 1 s (then removed), B from 2 to 3 s: never in the air together."""
    lines = ["FileType=text/acmi/tacview", "FileVersion=2.2",
             f"0,ReferenceLongitude={LON0}", f"0,ReferenceLatitude={LAT0}"]  # fmt: skip
    for k in range(61):
        t = k / RATE_HZ
        lines.append(f"#{t:.3f}")
        if t <= 1:
            lines.append(f"101,T=0|{t * 1e-4:.9f}|100")
        if t >= 2:
            lines.append(f"102,T=0.001|{t * 1e-4:.9f}|100")
        if k == RATE_HZ:
            lines.append("-101")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_pair_never_in_the_air_together(tmp_path):
    acmi = _write_disjoint(tmp_path / "d.acmi")
    ev = game_events(from_scene(load_scene(None, Overrides(input=acmi)), clip=False))
    d = ev["game"]
    assert d["together"] is False
    assert d["closest"] is None and d["close_passes"] == [] and d["scoring"] == []
    assert d["winner"] is None
    assert "never in the air at the same time" in events_text(ev)
    r = runner.invoke(app, ["scene", "events", str(acmi), "--json"])
    assert r.exit_code == 0, r.output


def test_turns_of_an_aircraft_that_starts_late():
    """No heading before 3 s, then a right turn at 1 rad/s: the turn is
    found (a leading NaN does not spoil the unwrapped heading)."""
    t = np.arange(0, 10, 0.05)
    hdg = np.where(t >= 3, t - 3, np.nan)
    vel = np.stack([20 * np.cos(hdg), 20 * np.sin(hdg), 0 * t], -1)
    segs, _ = turns(t, vel)
    right = [s for s in segs if s["turn"] == "right"]
    assert len(right) == 1 and right[0]["start"] == pytest.approx(3.0, abs=0.3)
    assert right[0]["mean_rate_deg_s"] == pytest.approx(57.3, abs=3.0)


def _two_turns(t):
    """Straight, a right turn at 20 deg/s from 5 to 8 s, straight, a left
    turn from 12 to 15 s, straight: the turns ``turns`` finds on ``t``."""
    rate = np.where((t > 5) & (t < 8), 20.0, np.where((t > 12) & (t < 15), -20.0, 0.0))
    hdg = np.concatenate([[0.0], np.cumsum(np.radians(rate[:-1]) * np.diff(t))])
    vel = np.stack([30 * np.cos(hdg), 30 * np.sin(hdg), 0 * t], -1)
    return turns(t, vel)[0]


@pytest.mark.parametrize("at", [0.001, 7.0123, 19.999])
def test_turns_on_a_grid_with_an_aircraft_appearing(at):
    """The game's grid holds the times aircraft appear and are removed
    (``scoring.with_boundaries``), so its steps are uneven: such a time just
    after the start (a first step of 1 ms), in a turn or just before the end
    leaves the smoothing as it is, and the turns are those of the even grid."""
    from flight_replay.scene.scoring import grid, with_boundaries

    even = _two_turns(grid(20.0))
    assert [s["turn"] for s in even] == ["straight", "right", "straight", "left", "straight"]
    uneven = _two_turns(with_boundaries(grid(20.0), [at]))
    assert [s["turn"] for s in uneven] == [s["turn"] for s in even]
    for a, b in zip(uneven, even, strict=True):
        assert (a["start"], a["end"]) == pytest.approx((b["start"], b["end"]), abs=0.06)


def test_short_stretches_are_measured_by_the_grid_step():
    """A stretch counts its samples by the grid's usual step, not by its
    first one: an aircraft appearing just after the start (a step of 1 ms)
    does not make a stretch long enough to keep look too short."""
    from flight_replay.scene.events import _join_short
    from flight_replay.scene.scoring import grid, with_boundaries

    for t in (grid(5.0), with_boundaries(grid(5.0), [0.001])):
        states = np.where((t >= 2.0) & (t < 2.49), 1, 0)  # ten samples: 0.5 s by the grid
        assert (_join_short(states, t, 0.48) == states).all()


def test_a_stretch_of_exactly_the_least_length_is_kept():
    """Ten samples on the grid are 0.5 s, the least a turn lasts: the
    rounding of the grid's steps does not make them a little shorter."""
    from flight_replay.scene.events import TURN_MIN_S, _join_short
    from flight_replay.scene.scoring import grid, with_boundaries

    for t in (grid(10.0), with_boundaries(grid(10.0), [0.001])):
        states = np.where((t >= 0.5 - 1e-6) & (t < 0.99), 1, 0)
        assert states.sum() == 10
        assert (_join_short(states, t, TURN_MIN_S) == states).all()


# --- what the overlay shows does not change the facts --------------------------------


def test_close_passes_do_not_depend_on_the_shown_speed(tmp_path):
    """The head-on pass with a file airspeed far above the track speed: the
    shown speed may be air or ground, the close pass is the same."""
    acmi = write_track_acmi(
        tmp_path / "h.acmi", {k: (lambda t, k=k: head_on(t)[k]) for k in ("101", "102")}, 20.0
    )
    lines = acmi.read_text().splitlines()
    acmi.write_text("\n".join(x + ",IAS=120" if x[:4] in ("101,", "102,") else x
                              for x in lines) + "\n")  # fmt: skip
    passes = {}
    for speed in ("air", "ground"):
        scene = tmp_path / f"{speed}.toml"
        scene.write_text(f'input = "h.acmi"\n[overlay.label]\nspeed = "{speed}"\n')
        ev = game_events(from_scene(load_scene(scene), clip=False))
        assert ev["aircraft"][0]["speed_ms"]["max"]["value"] == pytest.approx(
            120.0 if speed == "air" else 20.0, rel=0.01
        )
        passes[speed] = ev["game"]["close_passes"]
    assert passes["air"] == passes["ground"] and len(passes["air"]) == 1


def test_overlay_cones_and_events_share_one_timeline(tmp_path):
    write_track_acmi(
        tmp_path / "h.acmi", {k: (lambda t, k=k: head_on(t)[k]) for k in ("101", "102")}, 20.0
    )
    scene_file = tmp_path / "s.toml"
    scene_file.write_text('input = "h.acmi"\n[scoring]\nmax_range = 60\n[overlay.title]\n'
                          'text = "x"\n[cone]\n')  # fmt: skip
    scene = load_scene(scene_file)
    s = scene.scoring()
    assert s is scene.scoring() and s.rule.max_range_m == 60.0
    assert from_scene(scene).scoring is s
    pytest.importorskip("skia")
    assert scene.overlay(None).measures.timeline is s
