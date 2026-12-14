"""The automatic director (scene/direct): what it measures, the plans it
chooses, and the scene files it writes. Synthetic fights from
scripts/make_fights.py."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.camera import UP, Chase, Director, Fit, Shot, Top, View
from flight_replay.scene.config import Overrides, load_scene
from flight_replay.scene.direct import plan as P
from flight_replay.scene.direct.measure import measure, see
from flight_replay.scene.direct.write import replace_shots, shot_tables

ROOT = Path(__file__).parents[1]
SIZE = (1920, 1080)


@pytest.fixture(scope="module")
def fights():
    return runpy.run_path(str(ROOT / "scripts" / "make_fights.py"))


def _scene(fights, tmp_path, kind, seed=0, variant=None):
    var = variant or fights["Variant"]()
    return load_scene(fights["write"](tmp_path, kind, seed, var), Overrides())


def _view(eye, target, fov=40.0) -> View:
    return View(np.array(eye, float), np.array(target, float), UP, fov)


# --- measures --------------------------------------------------------------------------


def test_see_in_frame_out_of_frame_overlap_and_under_a_picture():
    v = _view([0.0, 0.0, -100.0], [100.0, 0.0, -100.0])
    pts = np.array([[[50.0, 0.0, -100.0]], [[50.0, 200.0, -100.0]]])  # ahead; far right
    s = see([v], pts, np.array([1.0, 1.0]), SIZE)
    assert s.inside[0].tolist() == [True, False]
    assert s.size[0, 0] == pytest.approx(1.0 * 1080 / (50 * math.tan(math.radians(20))))
    close = np.array([[[50.0, 0.0, -100.0]], [[50.0, 0.5, -100.0]]])
    assert see([v], close, np.array([1.0, 1.0]), SIZE).overlap[0]
    low = np.array([[[50.0, 0.0, -85.0]], [[50.0, 0.0, -100.0]]])  # below the centre
    s = see([v], low, np.array([1.0, 1.0]), SIZE, [(-1.0, -1.0, 1.0, -0.5)])
    assert s.under[0].tolist() == [True, False]


def test_a_chase_that_loses_the_opponent_counts_as_losing_it(fights, tmp_path):
    """The aircraft that must be seen do not depend on the camera mode."""
    s = _scene(fights, tmp_path, "headon")
    tr = s.tracks()
    lone = Director([Shot(0.0, Chase(target="102", range=10.0, fov=30.0))])
    both = Director([Shot(0.0, Fit(bearing=90.0, elevation=20.0))])
    r_lone = measure(lone, tr, s.size, s.frame_times()[::3], s.fps / 3)
    r_both = measure(both, tr, s.size, s.frame_times()[::3], s.fps / 3)
    assert r_lone.out > 0.2 and r_lone.out_longest_s > 1.0
    assert r_both.out == 0.0 and r_both.shots == 1


# --- plans -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lag(fights, tmp_path_factory):
    s = _scene(fights, tmp_path_factory.mktemp("lag"), "lag")
    tr = s.tracks()
    fight = P.fight_of(s, tr)
    cams = P.candidates(fight)
    return s, fight, cams, P.look(fight, cams)


def test_the_plan_keeps_the_rules(lag):
    """Shots at least the pace's length, no change at a protected time, and the
    whole plan costs no more than any one camera throughout."""
    _s, fight, cams, looked = lag
    for pace in P.PACES:
        p = P.auto(fight, cams, looked, pace)
        starts = [sh.start for sh in p.shots] + [fight.end]
        assert starts[0] == fight.start
        assert min(np.diff(starts)) >= P.PACES[pace][0] - 1e-6 or len(p.shots) == 1
        ks = [int(np.searchsorted(fight.times, t - 1e-9)) for t in starts[1:-1]]
        assert not any(fight.protected(k) for k in ks)
        _, _, tell, dizzy = P.PACES[pace]
        alone = min(float((x.cost - tell * x.story + dizzy * x.spin).sum()) for x in looked)
        assert p.cost <= alone + 1e-9
    assert isinstance(P.single_fit(fight, cams, looked).shots[0].camera, Fit)


def test_lively_tells_more_than_calm(lag):
    """In a long chase the lively pace takes the attacker's view; calm keeps one shot."""
    s, fight, cams, looked = lag
    calm = P.auto(fight, cams, looked, "calm")
    lively = P.auto(fight, cams, looked, "lively")
    assert len(calm.shots) == 1
    assert any(isinstance(sh.camera, Chase) for sh in lively.shots)
    r = measure(P.director_of(lively), fight.tracks, s.size, s.frame_times(), s.fps)
    assert r.out == 0.0 and r.side_flips == 0


def _relative(fight, plan):
    ax = fight.axis()
    out = []
    for sh in plan.shots:
        c = sh.camera
        if isinstance(c, Fit):
            out.append(("fit", round((c.bearing - ax) % 360) % 360, c.elevation))
        elif isinstance(c, Top):
            out.append(("top", round((c.up - ax) % 360) % 360))
        else:
            out.append(("chase", c.target, c.bearing, c.fov))
        out[-1] = (*out[-1], round(sh.start, 1))
    return out


def test_turned_or_resampled_fights_are_filmed_the_same_way(fights, tmp_path):
    """The plan depends on the fight, not on its compass direction or data rate;
    mirrored, the chase stands on the other side."""
    V = fights["Variant"]
    plans = {}
    for var in (V(), V("turned", turn_deg=117.0), V("10hz", rate_hz=10.0),
                V("mirrored", mirror=True)):  # fmt: skip
        s = _scene(fights, tmp_path / var.name, "lag", variant=var)
        fight = P.fight_of(s)
        cams = P.candidates(fight)
        plans[var.name] = _relative(fight, P.auto(fight, cams, P.look(fight, cams), "lively"))
    assert plans["turned"] == plans["base"] == plans["10hz"]
    mirrored = [(*p[:2], -p[2], *p[3:]) if p[0] == "chase" else p for p in plans["mirrored"]]
    base = [p if p[0] != "fit" else (p[0], (360 - p[1]) % 360, *p[2:]) for p in plans["base"]]
    assert mirrored == base


def test_a_fight_shorter_than_a_shot_gets_one_shot(fights, tmp_path):
    s = _scene(fights, tmp_path, "short")
    fight = P.fight_of(s)
    cams = P.candidates(fight)
    p = P.auto(fight, cams, P.look(fight, cams), "calm")
    assert len(p.shots) == 1 and p.shots[0].start == fight.start


# --- scene files -----------------------------------------------------------------------


SCENE = """input = "x.acmi"  # the fight

[output]
fps = 30

# the old first shot
[[shot]]
from = 0.0
camera = "fit"

[[shot]]
from = 3.0
camera = "top"

[overlay.title]
text = "T"
"""


def test_the_shots_replace_the_files_own_and_nothing_else():
    tables = shot_tables([Shot(0.0, Fit(bearing=95.5, elevation=15.0)),
                          Shot(4.5, Chase(target="101", range=22.0, bearing=-35.0))],
                         ["first", "second"])  # fmt: skip
    text = replace_shots(SCENE, tables, "# chosen")
    assert text.count("[[shot]]") == 2
    assert 'camera = "top"' not in text
    assert "bearing = 95.5" in text and "range = 22" in text and "bearing = -35" in text
    assert text.index("# chosen") < text.index("[[shot]]") < text.index("[overlay.title]")
    assert "[output]\nfps = 30" in text and 'text = "T"' in text


def test_scene_direct_writes_a_scene_that_loads(fights, tmp_path):
    scene = fights["write"](tmp_path / "in", "lag", 0, fights["Variant"]())
    out = tmp_path / "out" / "directed.toml"
    out.parent.mkdir()
    r = CliRunner().invoke(app, ["scene", "direct", str(scene), "--pace", "lively", "-o", str(out)])
    assert r.exit_code == 0, r.output
    s = load_scene(out, Overrides())
    assert s.file.path.resolve() == (scene.parent / "lag-0-base.acmi").resolve()
    assert any(sh.camera.name == "chase" for sh in s.shots)
    assert "measured" in r.output and "out 0%" in r.output
    r = CliRunner().invoke(app, ["scene", "direct", str(scene), "--pace", "fast"])
    assert r.exit_code != 0 and "calm, normal, lively" in r.output


# --- review fixes ------------------------------------------------------------------------


def _plan(scene, pace="normal"):
    fight = P.fight_of(scene)
    cams = P.candidates(fight)
    return fight, P.auto(fight, cams, P.look(fight, cams), pace)


def _video_lengths(fight, plan):
    starts = [fight.video_of(sh.start) for sh in plan.shots] + [fight.video_s]
    return np.diff(starts)


def test_shot_lengths_are_video_seconds(fights, tmp_path):
    """At speed 2 a shot of the pace's length lasts that long on screen, and
    no shot starts within half a second of video of the win."""
    scene = fights["write"](tmp_path, "lag", 0, fights["Variant"]())
    text = scene.read_text().replace("fps = 30", "fps = 30\nspeed = 2.0")
    scene.write_text(text)
    s = load_scene(scene, Overrides())
    assert s.speed == 2.0
    for pace in ("normal", "lively"):
        fight, p = _plan(s, pace)
        assert fight.video_s == pytest.approx((s.end - s.start) / 2, abs=0.05)
        lengths = _video_lengths(fight, p)
        assert len(p.shots) == 1 or min(lengths) >= P.PACES[pace][0] - 1e-6
        if fight.win is not None:
            win = fight.video_of(fight.win[1])
            assert all(abs(fight.video_of(sh.start) - win) > P.NEAR_WIN_S for sh in p.shots[1:])


def test_a_fight_just_short_of_two_shots_gets_one(fights, tmp_path):
    """4.96 s cannot hold two 2.5 s shots (sample rounding once let it)."""
    scene = fights["write"](tmp_path, "lag", 0, fights["Variant"]())
    scene.write_text(scene.read_text().replace("fps = 30", "fps = 30\nto = 4.96"))
    fight, p = _plan(load_scene(scene, Overrides()), "normal")
    assert len(p.shots) == 1 or min(_video_lengths(fight, p)) >= 2.5 - 1e-6


def test_slow_motion_and_a_hold_count_in_video(fights, tmp_path):
    scene = fights["write"](tmp_path, "lag", 0, fights["Variant"]())
    extra = "\n[[tempo]]\nfrom = 4.0\nto = 6.0\nrate = 0.25\n\n[[hold]]\nat = 8.0\nhold = 2.0\n"
    scene.write_text(scene.read_text() + extra)
    s = load_scene(scene, Overrides())
    fight, p = _plan(s, "lively")
    assert fight.video_s == pytest.approx(s.video_s, abs=0.05)
    lengths = _video_lengths(fight, p)
    assert len(p.shots) == 1 or min(lengths) >= P.PACES["lively"][0] - 1e-6
    assert len({sh.start for sh in p.shots}) == len(p.shots)  # never two starts in a hold


def test_an_aircraft_without_data_no_longer_counts(fights, tmp_path):
    """After the defender's data ends it is neither required nor drawn on screen
    for overlap, crowding or the side order (the cameras still hold it)."""
    s = _scene(fights, tmp_path, "early_end")
    fight = P.fight_of(s)
    pts = fight.points()
    gone = fight.times > s.tracks().subjects[1].span[1]
    assert gone.any() and np.isnan(pts[1, gone]).all() and np.isfinite(pts[0, gone]).all()
    cams = P.candidates(fight)
    p = P.auto(fight, cams, P.look(fight, cams), "normal")
    r = measure(P.director_of(p, s.tempo), s.tracks(), s.size, s.frame_times(), s.fps)
    assert r.out == 0.0


def test_the_attackers_view_needs_both_clearly_seen(lag):
    """No story value where the two are drawn on top of each other or cut by the edge."""
    _s, _fight, _cams, looked = lag
    for x in looked:
        told = x.story > 0
        if told.any():
            assert np.isfinite(x.side[told]).all()


def test_every_kind_of_fight_is_filmed_cleanly(fights, tmp_path):
    """Across the ten kinds: no aircraft lost from the picture, both seen while
    someone scores, no side flip at a cut, at every pace."""
    for kind in fights["KINDS"]:
        s = _scene(fights, tmp_path / kind, kind)
        fight = P.fight_of(s)
        cams = P.candidates(fight)
        looked = P.look(fight, cams)
        for pace in P.PACES:
            p = P.auto(fight, cams, looked, pace)
            r = measure(P.director_of(p, s.tempo), fight.tracks, s.size, s.frame_times()[::2],
                        s.fps / 2, [(a, b) for _, a, b in fight.scoring])  # fmt: skip
            assert r.out == 0.0, (kind, pace, r.line())
            assert r.scoring_seen >= 0.9, (kind, pace, r.line())
            assert r.side_flips == 0, (kind, pace, r.line())
            assert r.tiny == 0.0, (kind, pace, r.line())


def test_the_vertical_fight_pulls_up(fights):
    _t, rows, _ = fights["simulate"]("vertical", 0)
    h = rows["102"][:, 2]
    assert h.max() > h[0] + 40 and h.min() > 40


MODEL_SCENE = """input = "f.acmi"

[models.foo]
file = "plane.glb"

[[shot]]
camera = "fit"
"""


def test_paths_are_made_absolute_when_written_elsewhere(tmp_path):
    import tomllib

    from flight_replay.scene.direct.write import check_shot_form, rebase

    for scene in (MODEL_SCENE, MODEL_SCENE.replace('"f.acmi"', "'f.acmi'").replace(
            '"plane.glb"', "'plane.glb'")):  # fmt: skip
        data = tomllib.loads(rebase(scene, tmp_path))
        assert data["input"] == str(tmp_path / "f.acmi")
        assert data["models"]["foo"]["file"] == str(tmp_path / "plane.glb")
    check_shot_form(MODEL_SCENE)
    with pytest.raises(ValueError, match="inline array"):
        check_shot_form('input = "f.acmi"\nshot = [{camera = "fit"}]\n')
    with pytest.raises(ValueError, match="inline array"):
        check_shot_form('input = "f.acmi"\nshot = []\n')


def test_the_title_zone_is_measured(fights, tmp_path):
    """The overlay's title, clock and strip count as zones the director keeps
    the aircraft clear of, and the measures report time spent in them."""
    scene = fights["write"](tmp_path, "lag", 0, fights["Variant"]())
    s = load_scene(scene, Overrides())
    zones = s.screen_zones()
    assert zones, "the duel's overlay has a title, clock and strip"
    assert all(-1 <= x0 < x1 <= 1 and -1 <= y0 < y1 <= 1 for x0, y0, x1, y1 in zones)
    fight = P.fight_of(s)
    assert fight.zones == zones
    cams = P.candidates(fight)
    p = P.auto(fight, cams, P.look(fight, cams), "normal")
    r = measure(P.director_of(p, s.tempo), fight.tracks, s.size, s.frame_times()[::3],
                s.fps / 3, zones=zones)  # fmt: skip
    assert 0.0 <= r.zone <= 0.25


# --- blends, slow motion and the hold ----------------------------------------------------


def test_scoring_spans_merge_where_their_eases_meet():
    from types import SimpleNamespace

    from flight_replay.scene.direct.finish import moments, slow_spans

    F = SimpleNamespace(scoring=[("A", 1.0, 2.0), ("A", 2.5, 3.0), ("B", 6.0, 7.0)], win=("A", 7.0))

    assert slow_spans(F) == [(1.0, 3.0), (6.0, 7.0)]
    tempos, holds = moments(F, 0.5, 1.5)
    assert [(t["from"], t["to"], t["rate"]) for t in tempos] == [(1.0, 3.0, 0.5), (6.0, 7.0, 0.5)]
    assert holds == [{"at": 7.0, "hold": 1.5, "ease": 0.3}]
    assert moments(F) == ([], [])


def test_blends_only_where_they_fit(fights, tmp_path):
    """A blend never reaches the scoring or the win, ends well before the next
    change, and keeps within the shot check's rates; otherwise a cut stays."""
    from flight_replay.scene.direct.finish import GAP_S, add_blends
    from flight_replay.scene.shotcheck import blend_rates, changes_in_scoring

    s = _scene(fights, tmp_path, "circle")
    fight = P.fight_of(s)
    cams = P.candidates(fight)
    p = P.auto(fight, cams, P.look(fight, cams), "lively")
    tracks = s.tracks()
    shots = add_blends(p.shots, fight, tracks, 1.0)
    assert [x.start for x in shots] == [x.start for x in p.shots]
    d = Director(shots, fight.tempo)
    assert not any(r.fast for r in blend_rates(d, tracks, fight.tempo.speed))
    from flight_replay.scene.events import fight_events, from_scene

    assert changes_in_scoring(d, fight_events(from_scene(s))) == []
    for i, x in enumerate(shots):
        if x.blend > 0:
            assert x.clock == "video" and 1.0 <= x.blend <= 3.0
            nxt = shots[i + 1].start if i + 1 < len(shots) else fight.end
            assert fight.video_of(nxt) - fight.video_of(d.blend_end(i)) >= GAP_S - 0.05


def test_cli_adds_slow_motion_a_hold_and_blends(fights, tmp_path):
    scene = fights["write"](tmp_path, "headon", 0, fights["Variant"]())
    out = tmp_path / "out.toml"
    args = ["scene", "direct", str(scene), "--blend", "1", "--slow", "0.5", "--hold", "1.5"]
    r = CliRunner().invoke(app, [*args, "-o", str(out)])
    assert r.exit_code == 0, r.output
    text = out.read_text()
    assert "[[tempo]]" in text and "rate = 0.5" in text
    assert "[[hold]]" in text and "hold = 1.5" in text
    assert "slow 0.5, hold 1.5" in text
    s = load_scene(out, Overrides())
    assert not s.tempo.identity
    r = CliRunner().invoke(app, ["scene", "check", str(out)])
    assert r.exit_code == 0 and r.output.rstrip().endswith("ok"), r.output
    # the scene now has its own slow motion: adding more is refused
    r = CliRunner().invoke(app, ["scene", "direct", str(out), "--slow", "0.5"])
    assert r.exit_code != 0 and "already has [[tempo]]" in r.output
    for bad in (["--slow", "0"], ["--slow", "1.5"], ["--blend", "-1"], ["--hold", "-1"]):
        r = CliRunner().invoke(app, ["scene", "direct", str(scene), *bad])
        assert r.exit_code != 0, bad


def test_a_blend_never_runs_past_the_next_change_or_through_a_pass(fights, tmp_path):
    from flight_replay.scene.direct.finish import _fits, slow_spans

    s = _scene(fights, tmp_path, "headon")
    fight = P.fight_of(s)
    fit, top = Fit(), Top()
    long = [Shot(0.0, fit), Shot(2.0, top, blend=4.0, clock="video"), Shot(4.0, fit)]
    assert not _fits(Director(long, fight.tempo), fight, 1)  # ends 2 s past the next change
    assert fight.passes
    p = fight.passes[0]
    across = [Shot(0.0, fit), Shot(p - 0.5, top, blend=1.0, clock="video")]
    assert not _fits(Director(across, fight.tempo), fight, 1)
    from types import SimpleNamespace

    assert slow_spans(SimpleNamespace(scoring=[("A", 8.0, 8.0)])) == []


def test_no_shot_starts_on_a_hold_between_samples(fights, tmp_path):
    """A hold starting between planning samples: no shot starts at it."""
    scene = fights["write"](tmp_path, "lag", 0, fights["Variant"]())
    scene.write_text(scene.read_text() + "\n[[hold]]\nat = 2.46\nhold = 2.0\n")
    s = load_scene(scene, Overrides())
    for pace in ("normal", "lively"):
        fight, p = _plan(s, pace)
        assert all(abs(sh.start - 2.46) > 1e-6 for sh in p.shots)
        lengths = _video_lengths(fight, p)
        assert len(p.shots) == 1 or min(lengths) >= P.PACES[pace][0] - 0.11
