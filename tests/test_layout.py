"""Layouts: the cockpit as the large picture, side by side, and a shot's
own choice of the large picture."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.scene.layout import Layout
from tests.test_scene_config import write_acmi

SCENE = """
input = "game.acmi"

[output]
size = "320x180"
fps = 10

[[aircraft]]
object = "103"
show = false

[[shot]]
camera = "fit"
aircraft = ["101", "102"]
"""


def _scene(tmp_path, extra: str, shots: str = ""):
    from flight_replay.scene.config import load_scene

    write_acmi(tmp_path / "game.acmi")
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
    assert not Layout("cockpit", None).any_cockpit  # no game: the outside view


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


SLOW = """
[[tempo]]
from = 0.5
to = 1.5
rate = 0.25
ease = 0.2
"""


def test_a_shot_swaps_the_large_picture(tmp_path):
    """By flight time, not pace: with slow motion before the swap the pace
    at 1.9 s of flight is past 2."""
    s = _scene(tmp_path, "\n[overlay.inset]\nshow = true\n" + SLOW, SWAP.format(blend=""))
    lay, tm = s.layout(), s.tempo
    assert tm.pace(1.9) > 2.5
    assert [lay.cockpit_at(tm.pace(t)) for t in (1.0, 1.9, 2.0, 3.0, 5.0)] == [
        False, False, True, True, False]  # fmt: skip
    assert "main cockpit" in s.describe_shot(1)
    ov = s.overlay(None)  # the overlay reads the same layout
    assert ov.layout.cockpit_at(tm.pace(3.0)) and not ov.layout.cockpit_at(tm.pace(1.9))


def test_the_cockpit_view_depends_on_the_time_alone(tmp_path):
    """Past the end of its data the cockpit holds its last pose, whatever
    was asked before (frames may be rendered in any order); the velocity
    there is one-sided, not missing."""
    pytest.importorskip("trimesh")
    from flight_replay.scene.layout import main_view, pose_at

    s = _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    tracks, lay = s.tracks(), s.layout()
    view = main_view(lay, s.director(), tracks, s.size)
    end = s.tempo.pace(10.0)
    late = view(end + 2.0)
    view(s.tempo.pace(3.0))
    assert np.allclose(view(end + 2.0).eye, late.eye) and np.allclose(late.eye, view(end).eye)
    _, rot, vel = pose_at(tracks, lay.whose, 10.0)
    assert np.isfinite(rot).all() and np.isfinite(vel).all() and np.linalg.norm(vel) > 1.0


def test_the_overlay_with_the_cockpit_large(tmp_path):
    """No trail of its own over the cockpit; the HUD reads the strip's
    speed and height and the nose's heading."""
    pytest.importorskip("trimesh")
    s = _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    ov = s.overlay(None)
    whose = ov.layout.whose
    t = 5.0
    p = s.tempo.pace(t)
    keys = [mb.key for mb, *_ in ov.prepare(p).trails]
    assert ov.members[whose].key not in keys and len(keys) == 1
    got = {}
    ov.main_symbols.draw = lambda canvas, size, u, rot, vel, values: got.update(values)
    skia = pytest.importorskip("skia")
    canvas = skia.Surface(np.zeros((s.size[1], s.size[0], 4), np.uint8)).getCanvas()
    ov._main_symbols(canvas, t, (0, 0), s.size)
    m = ov.measures
    assert got["airspeed.ias"] == pytest.approx(m.at(m.speed[whose], t))
    assert got["alt.amsl"] == pytest.approx(m.at(m.height[whose], t))
    assert got["heading"] == pytest.approx(np.pi / 2, abs=0.05)  # A flies east


@pytest.mark.parametrize(
    ("extra", "blend", "expected"),
    [
        ("\n[overlay.inset]\nshow = true\n", "blend = 0.5\n", "which is a cut"),
        ("", "", "needs \\[overlay.inset\\] show = true"),
        ("\n[overlay.inset]\nshow = true\nsplit = true\n", "", "not with .overlay.inset. split"),
        ('\n[overlay.inset]\nshow = true\naircraft = "second"\n', "", "no small picture"),
    ],
)
def test_a_shot_main_that_cannot_be(tmp_path, extra, blend, expected):
    with pytest.raises(ValueError, match=expected):
        _scene(tmp_path, extra, SWAP.format(blend=blend))


def test_the_cockpit_large_needs_the_strip(tmp_path):
    """Without the small pictures (strip off) the overlay refuses a shot's
    cockpit rather than drawing the outside view's overlay over it."""
    s = _scene(tmp_path, "\n[overlay.inset]\nshow = true\n[overlay.strip]\nshow = false\n",
               SWAP.format(blend=""))  # fmt: skip
    with pytest.raises(ValueError, match="needs the cockpit pictures"):
        s.overlay(None)


def test_split_draws_no_hud_where_the_cockpit_has_no_data(tmp_path):
    """Split shows the cockpit picture only where the aircraft has data;
    the HUD over it follows (B's data ends at 10 s)."""
    pytest.importorskip("trimesh")
    s = _scene(tmp_path, '\n[overlay.inset]\nshow = true\nsplit = true\nwhose = "second"\n')
    ov = s.overlay(None)
    drawn = []
    ov.main_symbols.draw = lambda *a: drawn.append(a[-1])
    skia = pytest.importorskip("skia")
    canvas = skia.Surface(np.zeros((s.size[1], s.size[0], 4), np.uint8)).getCanvas()
    for t in (3.0, 12.0):
        ov._main_symbols(canvas, t, (160, 0), (160, 180))
    assert len(drawn) == 1


def test_a_lone_aircraft_cannot_have_the_cockpit_large(tmp_path):
    from flight_replay.scene.config import load_scene

    write_acmi(tmp_path / "game.acmi")
    lone = SCENE.replace('aircraft = ["101", "102"]', 'aircraft = ["101"]')
    lone += '\n[[aircraft]]\nobject = "102"\nshow = false\n' + SWAP.format(blend="")
    (tmp_path / "s.toml").write_text(lone + "\n[overlay.inset]\nshow = true\n")
    with pytest.raises(ValueError, match="needs a pursuit game"):
        load_scene(tmp_path / "s.toml").layout()


def test_without_the_overlay_the_outside_view_stays(tmp_path):
    """[overlay] show = false (and --no-overlay) leaves the shots' main
    aside: the outside view throughout."""
    s = _scene(tmp_path, "\n[overlay]\nshow = false\n", SWAP.format(blend=""))
    assert s.layout() == Layout()


def test_scene_direct_keeps_to_the_outside_view(tmp_path):
    from typer.testing import CliRunner

    from flight_replay.cli import app

    _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    out = CliRunner().invoke(app, ["scene", "direct", str(tmp_path / "s.toml")])
    assert out.exit_code != 0 and "outside view" in out.output


def test_the_cockpit_huds_speed_tape_follows_speed_unit(tmp_path):
    """[overlay] speed_unit: the speed tape of the HUD over the large cockpit
    picture is in that unit, as the strip is; auto keeps the unit set's."""
    pytest.importorskip("trimesh")

    def tape_unit(overlay: str) -> str:
        s = _scene(tmp_path, overlay + '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
        ov = s.overlay(None)
        hud = ov.main_symbols._for(640, 360, 1 / 3)
        (tape,) = [e for e in hud.elements if type(e).__name__ == "SpeedTape"]
        return tape.opt.unit or hud.units["speed"]

    assert tape_unit('\n[overlay]\nspeed_unit = "m/s"\n') == "m/s"
    assert tape_unit('\n[overlay]\nunits = "metric"\nspeed_unit = "kt"\n') == "kt"
    assert tape_unit("") == "m/s"  # metric, the default: as the strip
    assert tape_unit('\n[overlay]\nunits = "metric"\nspeed_unit = "km/h"\n') == "km/h"
    assert tape_unit('\n[overlay]\nunits = "aviation"\n') == "kt"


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


MOUNTED = """
[aircraft_defaults]
model = "pod"

[models.pod]
span = 2.0

[models.pod.view]
position = [-1.0, 0.0, -0.5]
pitch = -30
own_model = true
symbols = "viewfinder"
fov = 110
"""


def test_a_mounted_camera_is_the_large_cockpit_picture(tmp_path):
    """[models.NAME.view] also moves and turns the cockpit as the large
    picture: its place, direction, field of view, symbols and own model."""
    pytest.importorskip("trimesh")
    from flight_replay.scene.cockpit import vertical_fov
    from flight_replay.scene.layout import main_view, pose_at

    s = _scene(tmp_path, MOUNTED + '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    lay, tracks = s.layout(), s.tracks()
    assert lay.fov == 110 and lay.symbols == "viewfinder" and lay.own_model
    assert lay.hidden(1.0) == ()  # the aircraft's own model stays in its picture
    assert s.layout() is lay  # the model is loaded once
    ned, rot, _ = pose_at(tracks, lay.whose, 3.0)
    view = main_view(lay, s.director(), tracks, s.size)(s.tempo.pace(3.0))
    assert view.fov == pytest.approx(vertical_fov(110, 320 / 180))
    offset = rot.T @ (view.eye - ned)  # body axes: 1 m behind, 0.5 m below (z is down)
    assert np.allclose(offset, [-1.0, 0.0, 0.5], atol=1e-6)
    forward = rot.T @ (view.target - view.eye)
    forward /= np.linalg.norm(forward)
    assert np.allclose(forward, [np.cos(np.radians(30)), 0.0, np.sin(np.radians(30))], atol=1e-6)
    plain = _scene(tmp_path, '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n').layout()
    assert plain.turn is None and plain.hidden(1.0) == (plain.whose,)
    eye, looking = plain.camera(ned, rot)
    assert np.allclose(eye, ned) and looking is rot


def test_the_viewfinder_over_the_large_picture(tmp_path):
    """A mount's viewfinder marks replace the HUD over the large picture."""
    pytest.importorskip("trimesh")
    import skia

    s = _scene(tmp_path, MOUNTED + '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n')
    ov = s.overlay(None)
    surface = skia.Surface(320, 180)
    ov._main_symbols(surface.getCanvas(), 3.0, (0, 0), (320, 180))
    marks = surface.toarray()
    assert marks[..., 3].any()  # the corner brackets and the cross
    bare = MOUNTED.replace('symbols = "viewfinder"', 'symbols = "none"')
    ov = _scene(tmp_path, bare + '\n[overlay.inset]\nshow = true\nmain = "cockpit"\n').overlay(None)
    surface = skia.Surface(320, 180)
    ov._main_symbols(surface.getCanvas(), 3.0, (0, 0), (320, 180))
    assert not surface.toarray()[..., 3].any()
