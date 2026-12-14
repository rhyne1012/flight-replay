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
        assert not any(fight.protected(t) for t in starts[1:-1])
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
