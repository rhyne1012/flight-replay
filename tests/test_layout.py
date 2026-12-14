"""Layouts: the cockpit as the large picture, side by side, and a shot's
own choice of the large picture."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.scene.layout import Layout
from tests.test_scene_config import write_acmi

SCENE = """
input = "duel.acmi"

[output]
size = "320x180"
fps = 10

[[shot]]
camera = "fit"
aircraft = ["101", "102"]
"""


def _scene(tmp_path, extra: str, shots: str = ""):
    from flight_replay.scene.config import load_scene

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(SCENE + shots + extra)
    return load_scene(tmp_path / "s.toml")


def test_a_layout_answers_per_time():
    """A shot's own main changes the large picture from its start; the
    aircraft whose cockpit is shown is left out of the picture then."""
    lay = Layout("scene", 1, starts=(0.0, 4.0, 8.0), mains=(None, "cockpit", None))
    assert lay.any_cockpit and not lay.split
    assert [lay.cockpit_at(t) for t in (0.0, 3.9, 4.0, 7.9, 8.0)] == [
        False, False, True, True, False]  # fmt: skip
    assert lay.hidden(5.0) == (1,) and lay.hidden(1.0) == ()
    assert lay.picture_size((1920, 1080)) == (1920, 1080)
    whole = Layout("cockpit", 0)
    assert whole.cockpit_at(0.0) and whole.cockpit_at(99.0)
    side = Layout("split", 0)
    assert side.split and not side.any_cockpit and side.hidden(1.0) == ()
    assert side.picture_size((1920, 1080)) == (960, 1080)
    assert not Layout("cockpit", None).any_cockpit  # no duel: the outside view


def test_inset_options_that_cannot_go_together():
    from flight_replay.scene.overlay.config import OverlayConfig

    with pytest.raises(ValueError, match="split"):
        OverlayConfig.model_validate({"inset": {"show": True, "main": "cockpit", "split": True}})
    with pytest.raises(ValueError, match="aircraft"):
        OverlayConfig.model_validate(
            {"inset": {"show": True, "main": "cockpit", "whose": "second", "aircraft": "first"}}
        )
    ok = OverlayConfig.model_validate({"inset": {"show": True, "main": "cockpit"}})
    assert ok.inset.main_symbols == "hud"


def test_scene_layouts(tmp_path):
    """The scene resolves its layout; split frames the outside view for half
    the frame."""
    s = _scene(tmp_path, "\n[overlay.inset]\nshow = true\nsplit = true\n")
    lay = s.layout()
    assert lay.split and lay.picture_size(s.size) == (160, 180)
    assert s.tracks().aspect == pytest.approx(160 / 180)
    s = _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    assert s.layout().cockpit_at(0.0)
    assert _scene(tmp_path, "\n[overlay.inset]\nshow = true\n").layout() == Layout()


SWAP = """
[[shot]]
from = 2.0
camera = "fit"
main = "cockpit"
{blend}
[[shot]]
from = 4.0
camera = "fit"
"""


def test_a_shot_swaps_the_large_picture(tmp_path):
    s = _scene(tmp_path, "\n[overlay.inset]\nshow = true\n", SWAP.format(blend=""))
    lay = s.layout()
    assert [lay.cockpit_at(s.tempo.pace(t)) for t in (1.0, 3.0, 5.0)] == [False, True, False]
    assert "main cockpit" in s.describe_shot(1)


@pytest.mark.parametrize(
    ("extra", "blend", "expected"),
    [
        ("\n[overlay.inset]\nshow = true\n", "blend = 0.5\n", "which is a cut"),
        ("", "", "needs \\[overlay.inset\\] show = true"),
        ("\n[overlay.inset]\nshow = true\nsplit = true\n", "", "not with .overlay.inset. split"),
    ],
)
def test_a_shot_main_that_cannot_be(tmp_path, extra, blend, expected):
    with pytest.raises(ValueError, match=expected):
        _scene(tmp_path, extra, SWAP.format(blend=blend))


def test_scene_direct_keeps_to_the_outside_view(tmp_path):
    from typer.testing import CliRunner

    from flight_replay.cli import app

    _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    out = CliRunner().invoke(app, ["scene", "direct", str(tmp_path / "s.toml")])
    assert out.exit_code != 0 and "outside view" in out.output


def test_the_trimmed_hud_reads_the_strip_values():
    """main_symbols = "hud": the onboard HUD's attitude, heading, speed and
    height, drawn from values the overlay hands it."""
    skia = pytest.importorskip("skia")
    from flight_replay.hud.layout import Layout as HudLayout
    from flight_replay.scene.overlay.inset import HUD_CHANNELS, Symbols, symbol_elements

    tables = symbol_elements("hud")
    kinds = {e["type"] for e in tables}
    assert {"speed_tape", "altitude_tape", "heading_tape", "pitch_ladder"} <= kinds
    assert not kinds & {"flight_director", "mode_annunciator", "readout"}
    assert len(HudLayout.model_validate({"element": tables}).build(640, 360)) == len(tables)

    def drawn(values):
        frame = np.zeros((360, 640, 4), np.uint8)
        canvas = skia.Surface(frame).getCanvas()
        Symbols("hud", 80.0).draw(canvas, (640, 360), 1 / 3, np.eye(3),
                                  np.array([20.0, 0.0, 0.0]), values)  # fmt: skip
        return frame

    full = drawn(dict(zip(HUD_CHANNELS, (20.0, 50.0, 0.3), strict=True)))
    bare = drawn({})
    left = (slice(80, 220), slice(50, 100))  # the speed tape's box
    assert full[left].any() and not bare[left].any()
