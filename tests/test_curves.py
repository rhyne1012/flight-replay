"""Two values and their curves ([overlay.curves]), on the synthetic flight of its example."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import skia
from pydantic import ValidationError

from flight_replay.hud.draw import Pen
from flight_replay.hud.style import Style, StyleConfig
from flight_replay.scene.overlay.config import CurvesOptions, OverlayConfig
from flight_replay.scene.overlay.curves import Curves, spread, ticks
from flight_replay.scene.overlay.look import CURVES
from flight_replay.scene.tempo import TimeMap
from flight_replay.source.acmi import load_acmi, parse_acmi

ROOT = Path(__file__).resolve().parents[1]
SAFE = (96.0, 54.0, 1824.0, 1026.0)
BOTH = {"show": True, "channels": ["alt.agl", "user.Altimeter"], "unit": "m"}


@pytest.fixture(scope="module")
def acmi(tmp_path_factory):
    out = tmp_path_factory.mktemp("curves") / "new" / "two-values.acmi"
    r = subprocess.run([sys.executable, "scripts/make_two_values_acmi.py", str(out)],
                       capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 0, r.stderr
    return out


@pytest.fixture(scope="module")
def flight(acmi):
    return load_acmi(acmi).object("101").flight


def curves(flight, **options) -> Curves:
    cfg = CurvesOptions.model_validate({**BOTH, **options})
    return Curves(cfg, CURVES, flight, flight.duration, 4.0, TimeMap())


def drawn(c: Curves, t: float) -> np.ndarray:
    frame = np.full((1080, 1920, 4), 90, np.uint8)
    pen = Pen(skia.Surface(frame).getCanvas(), Style.resolve(StyleConfig(), 1080))
    c.draw(pen, 1.0, SAFE, t)
    return frame


def test_off_by_default_and_in_the_strips_place():
    from tests.test_overlay import pursuit_scene

    assert not CurvesOptions().show
    assert pursuit_scene()[1].curves is None
    two = {"show": True, "channels": ["roll", "pitch"]}
    with pytest.raises(ValueError, match=r"show = false in \[overlay.strip\]"):
        pursuit_scene(config=OverlayConfig.model_validate({"curves": two}))
    alone = {"strip": {"show": False}, "curves": two}
    ov = pursuit_scene(config=OverlayConfig.model_validate(alone))[1]
    x0, y0, x1, y1 = ov.curves.box(ov.safe)
    # the labels keep off it
    assert any(k[0] < x0 and k[1] < y0 and k[2] > x1 and k[3] > y1 for k in ov.keepouts)
    alone["curves"] = {**two, "aircraft": "109"}
    with pytest.raises(ValueError, match="109"):
        pursuit_scene(config=OverlayConfig.model_validate(alone))


@pytest.mark.parametrize(("wrong", "match"), [
    ({"channels": []}, "give two"),
    ({"channels": ["alt.agl"]}, "give two"),
    ({"names": ["ONE"]}, "names"),
    ({"colors": ["#ffffff", "red"]}, "two colours"),
    ({"marks": [{"at": -1, "text": "x"}]}, "at"),
])  # fmt: skip
def test_config_errors(wrong, match):
    with pytest.raises(ValidationError, match=match):
        CurvesOptions.model_validate({**BOTH, **wrong})


def test_errors_of_the_data(flight):
    with pytest.raises(ValueError, match=r"no channel 'user\.Speed'.*user\.Altimeter"):
        curves(flight, channels=["alt.agl", "user.Speed"])
    with pytest.raises(ValueError, match="single number"):
        curves(flight, channels=["alt.agl", "attitude.q"])
    with pytest.raises(ValueError, match="high must be above low"):
        curves(flight, low=10.0, high=5.0)


def test_round_ticks():
    assert ticks(0, 100, 2).tolist() == [0, 50, 100]
    assert ticks(-4, 22, 3).tolist() == [0, 5, 10, 15, 20]
    assert ticks(-0.3, 0.9, 2).tolist() == pytest.approx([0, 0.5])
    for low, high in ((0, 7), (3.1, 3.2), (-1e4, 5e5), (0.3, 2.2), (0, 9.99)):
        assert 2 <= len(ticks(low, high, 2)) <= 6
        assert 3 <= len(ticks(low, high, 3)) <= 8


def test_words_of_close_marks_do_not_cover_each_other():
    assert spread([100, 300], [40, 40], (0, 500), 10) == [80, 280]
    left = spread([100, 110, 495], [40, 60, 40], (0, 500), 10)
    assert left[0] + 40 + 10 <= left[1] + 0.1
    assert left[2] == 460
    assert left[0] < 80 and left[1] > 80


def test_values_follow_the_file(flight):
    c = curves(flight, second_unit="ft", second_scale=3.28084)
    assert c.values(0, 1.0)[0] == pytest.approx(40, abs=0.01)
    assert c.values(0, 11.5)[0] == pytest.approx(70, abs=0.1)
    assert c.values(1, 11.5)[0] < 65  # the slow instrument is behind
    assert c._text(c.first[0], 11.5) == "70" and c._text(c.second[0], 11.5) == "230"
    tenths = curves(flight, decimals=1)
    assert tenths._text(tenths.first[0], 11.5) == "70.0"


def test_nothing_later_than_the_frame_is_drawn(flight):
    marks = [{"at": 3.0, "text": "climbs"}, {"at": 13.0, "text": "descends"}]
    c = curves(flight, marks=marks)
    x0, y0, x1, y1 = (round(v) for v in c.plot(SAFE))
    empty, frame = drawn(c, 0.0), drawn(c, 8.0)
    now = round(x0 + (x1 - x0) * 8.0 / flight.duration)
    after = np.s_[y0 - 40 : y1 + 60, now + 12 : x1 + 30]
    assert (frame[after] == empty[after]).all()
    before = np.s_[y0 : y1 + 1, x0 + 12 : now]
    assert (frame[before] != empty[before]).any()
    assert (drawn(c, 14.0)[after] != empty[after]).any()


def test_a_hole_in_the_data_is_left_open_when_asked():
    head = "FileType=text/acmi/tacview\nFileVersion=2.2\n0,ReferenceTime=2026-01-01T00:00:00Z\n"
    rows = [f"#{k / 5}\n101,T=0|0|50,A=1.5" + ("" if 10 < k < 30 else f",B={k}")
            for k in range(51)]  # fmt: skip
    f = parse_acmi(head + "\n".join(rows)).object("101").flight
    two = {"channels": ["user.A", "user.B"]}
    assert curves(f, **two).values(1, 4.0)[0] == pytest.approx(20)  # joined, as ACMI means it
    open_ = curves(f, **two, gap=1.0)
    assert np.isnan(open_.values(1, [2.1, 4.0, 5.9])).all()
    assert open_.values(1, [1.9, 2.0, 6.0, 7.0]).tolist() == pytest.approx([9.5, 10, 30, 35])
    assert open_._text(open_.first[1], 4.0) == "--"
    # the last value at 10 s, the file goes on to 12 s: ACMI repeats the value there
    f = parse_acmi(head + "\n".join([*rows, "#12\n101,T=0|0|50,A=1.5"])).object("101").flight
    assert curves(f, **two).values(1, 12.0)[0] == pytest.approx(50)
    ended = curves(f, **two, gap=0.5)
    assert ended.values(1, 10.0)[0] == pytest.approx(50)
    assert np.isnan(ended.values(1, [10.1, 11.0, 12.0])).all()
    assert ended._text(ended.first[1], 12.0) == "--"
    # a new value in the file's last instant is a sample like any other
    f = parse_acmi(head + "\n".join([*rows, "#12\n101,T=0|0|50,A=1.5,B=60"])).object("101").flight
    assert curves(f, **two, gap=0.5).values(1, [11.9, 12.0])[1] == pytest.approx(60)


def test_the_example_scene_checks(acmi, tmp_path):
    from typer.testing import CliRunner

    from flight_replay.cli import app

    text = (ROOT / "examples/scenes/two-values.toml").read_text()
    scene = tmp_path / "scene.toml"
    scene.write_text(text.replace("../../output/two-values.acmi", str(acmi)))
    out = CliRunner().invoke(app, ["scene", "check", str(scene)])
    assert out.exit_code == 0, out.output
    scene.write_text(scene.read_text().replace("user.Altimeter", "user.Altimetre"))
    out = CliRunner().invoke(app, ["scene", "check", str(scene)])
    assert out.exit_code != 0 and "user.Altimetre" in out.output
