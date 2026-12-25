"""Fleet scenes (scene/fleet): colours, opacity, the scene file, and a few
small renders, all on synthetic fleets (scripts/make_fleet.py)."""

from __future__ import annotations

import dataclasses
import runpy
from pathlib import Path

import numpy as np
import pytest

from flight_replay.scene.config import SceneError
from flight_replay.scene.fleet.config import (
    ColorOptions,
    ShowOptions,
    describe_fleet,
    load_fleet_scene,
    peek,
)
from flight_replay.scene.fleet.style import FleetStyle, colormap, hex_rgb
from flight_replay.source.tracks import load_tracks

ROOT = Path(__file__).resolve().parents[1]
FLEET_REFERENCE = ROOT / "tests" / "reference" / "scene"


@pytest.fixture(scope="module")
def fleet_file(tmp_path_factory) -> Path:
    make = runpy.run_path(str(ROOT / "scripts" / "make_fleet.py"))
    path = tmp_path_factory.mktemp("fleet") / "fleet.npz"
    np.savez(path, **make["simulate"](12, 0))
    return path


@pytest.fixture(scope="module")
def tracks(fleet_file):
    return load_tracks(fleet_file)


def style(tracks, color=None, show=None) -> FleetStyle:
    return FleetStyle(tracks, ColorOptions(**(color or {})), ShowOptions(**(show or {})))


# --- colour ---------------------------------------------------------------------------


def test_colormap_ends_and_middle():
    c = colormap("trim", np.array([0.0, 0.5, 1.0]))
    assert c[0] == pytest.approx(hex_rgb("#22d65a"))
    assert c[1] == pytest.approx(hex_rgb("#ffd21a"))
    assert c[2] == pytest.approx(hex_rgb("#ff3b2f"))
    assert colormap(["#000000", "#ffffff"], np.array([2.0]))[0] == pytest.approx([1, 1, 1])


def test_colour_by_group_is_one_colour_per_group(tracks):
    s = style(tracks, {"by": "group", "colors": {"A": "#ff0000"}})
    rgb = s.colors(1.0)
    a = s.groups == "A"
    assert rgb[a] == pytest.approx(np.tile([1.0, 0, 0], (a.sum(), 1)))
    assert len({tuple(c) for c in rgb[~a]}) == 1
    lg = s.legend()
    assert lg.kind == "groups" and [g for g, _ in lg.items] == ["A", "B"]


def test_colour_by_channel_over_time_and_per_flight(tracks):
    s = style(tracks, {"by": "channel", "channel": "score", "range": [1.0, 3.0]})
    assert (s.low, s.high) == (1.0, 3.0)
    assert not np.allclose(s.colors(0.2), s.colors(6.0))  # time-varying
    p = style(tracks, {"by": "channel", "channel": "score", "over": "peak"})
    assert np.allclose(p.colors(0.2), p.colors(6.0))  # one colour per flight
    assert p.low < p.high  # automatic range


def test_unknown_channel_is_explained(tracks):
    with pytest.raises(ValueError, match="no channel 'nope'"):
        style(tracks, {"by": "channel", "channel": "nope"})


# --- opacity --------------------------------------------------------------------------


def test_highlight_dims_the_others(tracks):
    key = tracks.ids[3]
    s = style(tracks, show={"highlight": [key], "dim": 0.2, "below_ground": "show"})
    a = s.opacity(0.5)
    assert a[3] == pytest.approx(1.0)
    assert np.delete(a, 3) == pytest.approx(0.2)


def test_lost_flights_fade_then_vanish(tracks):
    s = style(tracks, show={"lost": "lost", "after_lost": "fade", "fade": 1.0})
    lost = np.isfinite(s.lost_at)
    assert lost.any(), "the synthetic fleet loses some flights"
    i = int(np.flatnonzero(lost)[0])
    t0 = s.lost_at[i]
    assert s.opacity(t0 - 0.1)[i] == pytest.approx(1.0)
    assert 0.0 < s.opacity(t0 + 0.5)[i] < 1.0
    assert s.opacity(t0 + 1.5)[i] == 0.0


def test_after_end_hide_and_hold(tracks):
    short = int(np.argmin(s_last := tracks.spans()[:, 1]))
    end = s_last[short]
    if end >= tracks.t[-1]:
        pytest.skip("every synthetic flight runs to the end")
    hold = style(tracks, show={"after_end": "hold", "below_ground": "show"})
    hide = style(tracks, show={"after_end": "hide", "below_ground": "show"})
    assert hold.opacity(end + 0.5)[short] == pytest.approx(1.0)
    assert hide.opacity(end + 0.5)[short] == 0.0


# --- the scene file -------------------------------------------------------------------


def test_peek_tells_fleet_from_game(tmp_path, fleet_file):
    f = tmp_path / "s.toml"
    f.write_text(f'[tracks]\nfile = "{fleet_file}"\n')
    assert peek(f) is not None
    g = tmp_path / "d.toml"
    g.write_text('input = "x.acmi"\n')
    assert peek(g) is None


def test_scene_summary_and_panels(tmp_path, fleet_file):
    data = {
        "tracks": {"file": str(fleet_file), "layout": {"mode": "grid", "columns": 4}},
        "output": {"size": "320x180"},
        "fleet": {"color": {"by": "group"}},
        "panel": [
            {"caption": "A", "fleet": {"show": {"groups": ["A"]}}},
            {"caption": "B", "fleet": {"show": {"groups": ["B"]}},
             "annotations": {"counter": [{"label": "ok", "channel": "score", "below": 1}]}},
        ],
    }  # fmt: skip
    s = load_fleet_scene(tmp_path / "s.toml", data)
    assert [p.caption for p in s.panels] == ["A", "B"]
    assert s.panels[1].config.annotations.counter[0].label == "ok"
    assert not s.panels[0].config.annotations.counter
    text = s.summary()
    assert "flights   12" in text


def test_scene_errors_name_the_key(tmp_path, fleet_file):
    with pytest.raises(SceneError, match=r"colour|color"):
        load_fleet_scene(
            tmp_path / "s.toml",
            {"tracks": {"file": str(fleet_file)}, "fleet": {"color": {"by": "shade"}}},
        )
    with pytest.raises((SceneError, ValueError)):
        load_fleet_scene(tmp_path / "s.toml", {"tracks": {"file": str(tmp_path / "none.npz")}})


def test_every_fleet_option_has_help():
    items = describe_fleet()
    assert {"tracks", "fleet", "fleet.color", "annotations", "panel"} <= {
        i["table"].strip("[]") for i in items
    }
    for item in items:
        assert item["summary"], item["table"]
        for o in item["options"]:
            assert o["help"], f"{item['table']}.{o['name']} has no help comment"


# --- rendering (small counts) ---------------------------------------------------------


def scene_data(fleet_file, **over):
    data = {
        "tracks": {"file": str(fleet_file), "layout": {"mode": "grid", "columns": 4}},
        "output": {"size": "320x180"},
        "environment": {"ground_style": "grid"},
        "fleet": {"color": {"by": "channel", "channel": "score", "range": [1, 3]},
                  "show": {"lost": "lost"}},
        "annotations": {"title": {"text": "Fleet"},
                        "counter": [{"label": "near trim", "channel": "score", "below": 1.0}]},
        "shot": [{"camera": "follow", "range": 35, "bearing": 225, "elevation": 20}],
    }  # fmt: skip
    data.update(over)
    return data


def test_fleet_renders_with_few_draw_calls(gpu, tmp_path, fleet_file):
    from flight_replay.scene.fleet.renderer import ALPHA_STEP, COLOR_STEPS, is_drawn

    show = {"below_ground": "show", "after_end": "hold"}
    one = load_fleet_scene(tmp_path / "s.toml", scene_data(
        fleet_file, fleet={"color": {"by": "fixed"}, "show": show}))  # fmt: skip
    r = one.renderer(supersample=1.0).renderers[0]
    frame = r.render(2.0)
    assert frame.shape == (180, 320, 4)
    assert frame[..., :3].std() > 5  # not blank
    assert is_drawn(r.last_opacity).sum() == 12
    assert r.draw_calls == 1  # twelve aircraft of one look: one batch
    meshes = [m for pool in r._pool.values() for m in pool]
    r.render(2.5)
    assert [m for pool in r._pool.values() for m in pool] == meshes  # reused, not rebuilt
    groups = load_fleet_scene(tmp_path / "s.toml", scene_data(
        fleet_file, fleet={"color": {"by": "group"}, "show": show}))  # fmt: skip
    g = groups.renderer(supersample=1.0).renderers[0]
    g.render(2.0)
    assert g.draw_calls == 2  # one per group
    s = load_fleet_scene(tmp_path / "s.toml", scene_data(fleet_file))
    c = s.renderer(supersample=1.0).renderers[0]
    c.render(2.0)
    op = c.last_opacity
    rgb = np.clip(np.round(c.style.colors(2.0) * (COLOR_STEPS - 1)), 0, COLOR_STEPS - 1)
    bins = {(*rgb[i], round(op[i] / ALPHA_STEP)) for i in np.flatnonzero(is_drawn(op))}
    assert c.draw_calls == len(bins) < 12  # one per colour and opacity bin


def test_fleet_ribbons_and_panels_render(gpu, tmp_path, fleet_file):
    def frame(trail, groups_b=("B",)):
        data = scene_data(
            fleet_file,
            fleet={"trail": trail, "shadows": False},
            annotations={"show": False},
            panel=[{"caption": "one"},
                   {"caption": "two", "fleet": {"show": {"groups": list(groups_b)}}}],
        )  # fmt: skip
        s = load_fleet_scene(tmp_path / "s.toml", data)
        comp = s.renderer(supersample=1.0)
        return comp.render(3.0)[..., :3].astype(int), comp.rects

    ribbon, rects = frame({"style": "ribbon", "color": "history", "length": 2.0})
    bare, _ = frame({"length": 0.0})
    assert ribbon.shape == (180, 320, 3)
    for x0, y0, x1, y1 in rects:
        part = ribbon[y0:y1, x0:x1]
        assert part.std() > 5  # each panel shows something
        changed = np.abs(part - bare[y0:y1, x0:x1]).max(axis=-1) > 30
        assert changed.mean() > 0.002  # the ribbons are drawn in each panel
    (a0, _, a1, _), (b0, _, b1, _) = rects
    w = min(a1 - a0, b1 - b0)

    def apart(img):  # share of pixels that differ between the two panels
        return (np.abs(img[:, a0 : a0 + w] - img[:, b0 : b0 + w]).max(axis=-1) > 30).mean()

    both, _ = frame({"style": "ribbon", "color": "history", "length": 2.0}, ("A", "B"))
    assert apart(both) < 0.04  # the same flights: the panels agree (a pixel of width aside)
    assert apart(ribbon) > 0.08  # panel two draws group B only


# The fleet's look before 0.13, every default of then written out: the dark
# test-range surface under the clear sky, green to red, flat plates, Barlow.
BARLOW = "BarlowSemiCondensed-Medium.ttf"
DARK_GRID = {"minor": 10, "major": 50, "color": "#3c4148", "minor_color": "#596069",
             "major_color": "#7b8590", "minor_width": 0.15, "major_width": 0.4, "fill": "plain",
             "contrast": 1.0}  # fmt: skip


def look_0_12(data):
    data = {**data}
    data["environment"] = {"palette": "clear", "ground_style": "grid", "grid": DARK_GRID}
    data["fleet"] = {**data["fleet"], "color": {**data["fleet"]["color"], "colormap": "trim"}}
    ann = data["annotations"]
    data["annotations"] = {
        **ann, "plate": "flat",
        "title": {**ann["title"], "font": BARLOW, "subtitle_font": BARLOW},
        "counter": [{**c, "color": "#22d65a"} for c in ann["counter"]],
    }  # fmt: skip
    return data


@pytest.mark.parametrize("name", ["fleet-grid", "fleet-default"])
def test_fleet_reference_image(gpu, tmp_path, fleet_file, name):
    """fleet-grid: the look before 0.13, still to be had; fleet-default: a
    scene file that sets none of the look."""
    from tests.reference_images import reference_or_update, write_diff
    from tests.test_scene_reference import compare

    data = scene_data(fleet_file)
    del data["environment"]
    if name == "fleet-grid":
        data = look_0_12(data)
    s = load_fleet_scene(tmp_path / "s.toml", data)
    actual = s.renderer().render(3.0).copy()
    expected = reference_or_update("fleet", FLEET_REFERENCE / f"{name}.png", actual)
    if expected is None:
        return
    c = compare(expected, actual)
    if not c.ok:
        out = write_diff(f"scene-{name}", expected, actual, c.changed_pixels(actual.shape))
        pytest.fail(f"{name} on {gpu}: {c.describe()}; see {out}")


# --- ground and model ---------------------------------------------------------------------


def test_grid_ground_texture_has_lines():
    from flight_replay.scene.environment import Grid, grid_texture, grid_uv

    g = Grid(minor=10.0, major=50.0)
    tex = grid_texture(g, px=250)
    assert tex.shape == (250, 250, 4)
    row = tex[125, :, 0].astype(int)
    assert row.max() > row.min()  # lines brighter than the ground
    uv = grid_uv(np.array([0.0, 50.0]), np.array([25.0, 0.0]), g)
    assert uv.ravel() == pytest.approx([0.5, 0.0, 0.0, -1.0])


MEADOW = ((150, 178, 120), (165, 190, 135), (190, 196, 150), (146, 172, 112))


@pytest.mark.parametrize("fill", ["plain", "grass", "mown", "patch", "fields"])
def test_grid_fills_lie_under_the_same_lines_and_repeat_without_a_seam(fill):
    from flight_replay.scene.environment import Grid, grid_fill, grid_texture

    g = Grid(minor=20.0, major=400.0, color="#a5be87", minor_color="#869f69",
             major_color="#869f69", minor_width=0.4, major_width=0.4, fill=fill)  # fmt: skip
    tex = grid_texture(g, px=400, fields=MEADOW)
    assert tex.shape == (400, 400, 4) and (tex[..., 3] == 255).all()
    if fill == "plain":
        assert grid_fill(g, MEADOW, 400) is None
        assert np.array_equal(tex, grid_texture(Grid(**{**g.__dict__}), px=400))
        return
    plain = grid_texture(Grid(**{**g.__dict__, "fill": "plain"}), px=400)
    line = (plain[..., :3] != np.array([0xA5, 0xBE, 0x87])).any(axis=-1)  # the same lines
    assert line.any() and not line.all()
    assert np.ptp(tex[..., 1][~line]) > 8  # the fill varies
    # the lines are the colour under them, darker as #869f69 is against #a5be87
    fill_under = grid_fill(g, MEADOW, 400)
    ratio = tex[..., 1][line].astype(float) / fill_under[..., 1][line]
    assert ratio.min() >= 0.9 * 0x9F / 0xBE and ratio.max() <= 1.0 + 1e-6 + 1 / 100
    # the tile repeats without a seam: across its edge it changes no more than
    # across the lines inside it (the edge is a major line in every fill)
    t = tex[..., :3].astype(float)
    inner = np.abs(t[5:395, 19] - t[5:395, 20]).mean()  # across the line at 20 m
    assert np.abs(t[5:395, -1] - t[5:395, 0]).mean() <= 1.5 * inner + 2.0


@pytest.mark.parametrize("color", ["#000000", "#008000", "#0a8020"])
def test_grid_fill_under_a_colour_with_a_dark_channel(color):
    """A channel of the grid's color at or near zero has no usable ratio: the
    fill stays as it is off the lines (not black), and the lines are the fill
    plus their difference from color (not blown out)."""
    from flight_replay.scene.environment import Grid, grid_fill, grid_texture

    g = Grid(minor=20.0, major=400.0, color=color, minor_color="#404040",
             major_color="#404040", minor_width=0.4, major_width=0.4, fill="fields")  # fmt: skip
    tex = grid_texture(g, px=400, fields=MEADOW)[..., :3].astype(float)
    under = grid_fill(g, MEADOW, 400)
    off = (slice(44, 56), slice(44, 56))  # inside a square, clear of the lines
    assert np.allclose(tex[off], np.clip(np.round(under[off]), 0, 255), atol=1.0)
    dark = np.array([int(color[k : k + 2], 16) < 16 for k in (1, 3, 5)])
    line = (tex[5:395, 20] - under[5:395, 20])[:, dark]  # the line at 20 m, dark channels
    assert (line > -1.0).all() and line.max() <= 0x40 + 1.0


def test_grid_fields_are_rectangles_in_the_palettes_colours():
    from flight_replay.scene.environment import FIELD_SQUARES, Grid, _field_owners, grid_fill

    owner = _field_owners(20, np.random.default_rng(0))
    assert (owner >= 0).all()
    for k in np.unique(owner):
        js, iss = np.nonzero(owner == k)
        h, w = np.ptp(js) + 1, np.ptp(iss) + 1
        assert len(js) == h * w  # a rectangle inside the tile
        assert FIELD_SQUARES[0] <= min(h, w) and max(h, w) <= FIELD_SQUARES[1]
    assert len(np.unique(owner)) < 20 * 20 / 2  # most are larger than one square
    g = Grid(minor=20.0, major=400.0, fill="fields")
    one = grid_fill(g, ((100, 150, 60),), 200)
    assert one.reshape(-1, 3).mean(axis=0) == pytest.approx([100, 150, 60], rel=0.06)
    colours = grid_fill(g, MEADOW, 200)
    flat = grid_fill(Grid(**{**g.__dict__, "contrast": 0.0}), MEADOW, 200)
    strong = grid_fill(Grid(**{**g.__dict__, "contrast": 2.0}), MEADOW, 200)
    spread = [float(np.std(f.reshape(-1, 3), axis=0).sum()) for f in (flat, colours, strong)]
    assert spread[0] < spread[1] < spread[2]  # contrast spreads the fields' colours


def test_grid_texture_is_cached_by_every_setting(monkeypatch, tmp_path):
    from flight_replay.hud.background import PALETTES
    from flight_replay.scene import environment as env

    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(tmp_path))
    monkeypatch.setattr(env, "GRID_TEXTURE_PX", 64)
    env.cached_texture.cache_clear()
    made = env.grid_texture
    small = lambda grid, px=64, fields=None: made(grid, 64, fields)  # noqa: E731
    monkeypatch.setattr(env, "grid_texture", small)
    clear, other = PALETTES["clear"], dataclasses.replace(PALETTES["clear"], fields=MEADOW)
    g = env.Grid(minor=10.0, major=50.0)

    def files():
        return len(list((tmp_path / "cache" / "scene").glob("grid-*.npy")))

    env.cached_texture("grid", clear, g)
    env.cached_texture("grid", other, g)
    assert files() == 1  # a plain grid does not read the field colours
    for kw in ({"fill": "fields"}, {"fill": "fields", "contrast": 2.0}, {"fill": "grass"}):
        env.cached_texture("grid", clear, dataclasses.replace(g, **kw))
    env.cached_texture("grid", other, dataclasses.replace(g, fill="fields"))
    assert files() == 5
    env.cached_texture.cache_clear()
    a = env.cached_texture("grid", other, dataclasses.replace(g, fill="fields"))
    assert np.array_equal(a, small(dataclasses.replace(g, fill="fields"), fields=MEADOW))
    env.cached_texture.cache_clear()


def test_simplified_model_meets_the_budget():
    pytest.importorskip("trimesh")
    import trimesh

    from flight_replay.scene.model import Model, Part, merged, placeholder_model, simplified

    base = placeholder_model(2.0)
    part = merged(base)
    mesh = trimesh.Trimesh(part.positions, part.indices, process=False)
    for _ in range(3):
        mesh = mesh.subdivide()
    heavy = Model(
        (Part("heavy", mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32),
              mesh.vertex_normals.astype(np.float32)),),
        base.to_body, base.origin, base.span, base.radius,
    )  # fmt: skip
    small = simplified(heavy, 3000)
    assert small.triangles <= 3000 < heavy.triangles
    assert small.span == heavy.span
    lo, hi = small.parts[0].positions.min(0), small.parts[0].positions.max(0)
    assert hi - lo == pytest.approx(mesh.vertices.max(0) - mesh.vertices.min(0), rel=0.1)


# --- review regressions -------------------------------------------------------------------


def tiny_fleet(path: Path, **extra) -> Path:
    """Two flights north at 10 m/s, 100 m up, samples at 0, 1, 2 s."""
    t = np.array([0.0, 1.0, 2.0])
    data = {
        "t": t,
        "north": np.stack([10 * t, 10 * t]),
        "east": np.array([[0.0] * 3, [20.0] * 3]),
        "up": np.full((2, 3), 100.0),
        "score": np.array([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]]),
        "group": np.array(["A", "B"]),
    }
    data.update(extra)
    np.savez(path, **data)
    return path


def test_fleet_camera_sees_what_is_drawn(tmp_path):
    from flight_replay.scene.fleet.renderer import camera_tracks, drawn_positions

    f = tiny_fleet(tmp_path / "f.npz", vis=np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]))
    s = load_fleet_scene(tmp_path / "s.toml", {"tracks": {"file": str(f)},
                                               "fleet": {"show": {"visible": "vis"}}})  # fmt: skip
    p = s.panels[0]
    ct = camera_tracks(p, 1.0, 16 / 9)
    times = np.array([0.0, 1.0, 1.25, 1.49, 1.51, 1.75, 2.0])
    drawn = p.style.opacity(times)[0] > 0
    assert list(drawn) == [True, True, True, True, False, False, False]
    cam = ct.positions([0], times)[0]
    assert list(np.isfinite(cam).all(axis=-1)) == list(drawn)
    assert cam[2] == pytest.approx([12.5, 0.0, -100.0])
    sub, _ = ct.poses(0, times)
    assert list(np.isfinite(sub).all(axis=-1)) == list(drawn)
    assert drawn_positions(p, times)[0, 2] == pytest.approx(cam[2])


def _two_panels(tmp_path, base_color, second_color, legend=None):
    a = np.array([[0.0, 0.5, 1.0], [0.0, 0.2, 0.9]])
    f = tiny_fleet(tmp_path / "f.npz", a=a, b=a * 100)
    data = {"tracks": {"file": str(f)}, "fleet": {"color": base_color},
            "panel": [{}, {"fleet": {"color": second_color}}]}  # fmt: skip
    if legend:
        data["annotations"] = {"legend": legend}
    return load_fleet_scene(tmp_path / "s.toml", data)


def test_panels_of_different_scales_get_their_own_legends(tmp_path):
    s = _two_panels(tmp_path, {"by": "channel", "channel": "a"}, {"channel": "b"})
    lg = s.legends()
    assert len(lg) == 2  # one shared legend would label the second panel 0 to 1
    for p, one in zip(s.panels, lg, strict=True):
        assert (one.low, one.high) == (p.style.low, p.style.high)
    assert lg[1].high > 50 > lg[0].high


def test_panels_of_one_channel_share_an_automatic_scale(tmp_path):
    s = _two_panels(tmp_path, {"by": "channel", "channel": "a"},
                    {"channel": "a"}, legend={"title": "a"})  # fmt: skip
    s2 = _two_panels(tmp_path, {"by": "channel", "channel": "a", "over": "peak"},
                     {"channel": "a"})  # fmt: skip
    for scene in (s, s2):
        lows = {(p.style.low, p.style.high) for p in scene.panels}
        assert len(lows) == 1 and len(scene.legends()) == 1
    p0, p1 = s2.panels
    assert p0.style.colors(0.0) == pytest.approx(p1.style.colors(0.0))


def test_same_explicit_scale_keeps_one_legend(tmp_path):
    s = _two_panels(tmp_path, {"by": "channel", "channel": "a", "range": [0, 1]},
                    {"channel": "b"}, legend={"title": "score"})  # fmt: skip
    lg = s.legends()
    assert len(lg) == 1 and lg[0].title == "score" and (lg[0].low, lg[0].high) == (0, 1)


def test_annotation_dependencies_are_checked_at_load(tmp_path):
    f = tiny_fleet(tmp_path / "f.npz")
    counter = {"label": "x", "channel": "nope", "below": 1}
    with pytest.raises(SceneError, match=r"counter\[0\]\.channel: no channel 'nope'"):
        load_fleet_scene(tmp_path / "s.toml", {"tracks": {"file": str(f)},
                                               "annotations": {"counter": [counter]}})  # fmt: skip
    counter = {"label": "x", "channel": "score", "below": 1, "of": "group", "by": "lane"}
    with pytest.raises(SceneError, match=r"panel\[1\].*counter\[0\]\.by: no metadata field"):
        load_fleet_scene(tmp_path / "s.toml", {
            "tracks": {"file": str(f)},
            "panel": [{}, {"annotations": {"counter": [counter]}}],
        })  # fmt: skip


def test_panels_keep_their_own_model_and_shape(tmp_path):
    pytest.importorskip("trimesh")
    f = tiny_fleet(tmp_path / "f.npz")
    s = load_fleet_scene(tmp_path / "s.toml", {
        "tracks": {"file": str(f)}, "output": {"size": "1920x1080"},
        "models": {"big": {"span": 12.0, "scale": 2.0}},
        "panel": [{}, {"fleet": {"model": "big", "triangles": 500}}],
    })  # fmt: skip
    small, big = s.load_models()
    assert big.span == pytest.approx(12.0) and small.span != pytest.approx(12.0)
    assert big.triangles <= 500
    rects = s.panel_rects()
    assert len(rects) == 2 and rects[1][2] == 1920
    for k, (x0, y0, x1, y1) in enumerate(rects):
        assert s.tracks(panel=k).aspect == pytest.approx((x1 - x0) / (y1 - y0))
    assert s.tracks(panel=1).radius[0] == pytest.approx(big.radius * 2.0)
    assert "model     panel 2: big" in s.summary()


def test_scene_check_reads_every_panel(tmp_path):
    from typer.testing import CliRunner

    from flight_replay.cli import app

    pytest.importorskip("trimesh")
    f = tiny_fleet(tmp_path / "f.npz")
    (tmp_path / "s.toml").write_text(
        f'[tracks]\nfile = "{f}"\n[output]\nsize = "1920x1080"\n'
        '[[panel]]\ncaption = "a"\n'
        '[[panel]]\ncaption = "b"\n'
        '[[panel.shot]]\ncamera = "follow"\n[[panel.shot]]\nstart = 1.0\nblend = 0.1\n'
        'camera = "follow"\nbearing = 90\n'
    )
    out = CliRunner().invoke(app, ["scene", "check", str(tmp_path / "s.toml")])
    assert out.exit_code == 0, out.output
    assert "panel 2: into shot 2" in out.output
    assert "warning   panel 2:" in out.output


def test_counters_say_which_flights_they_count(tmp_path):
    from flight_replay.scene.fleet.annotate import counted

    f = tiny_fleet(tmp_path / "f.npz", score=np.full((2, 3), 0.5),
                   vis=np.array([[1.0] * 3, [0.0] * 3]))  # fmt: skip
    counters = [{"label": "ok", "channel": "score", "below": 1},
                {"label": "ok", "channel": "score", "below": 1, "among": "shown"}]  # fmt: skip
    s = load_fleet_scene(tmp_path / "s.toml", {"tracks": {"file": str(f)},
                         "fleet": {"show": {"visible": "vis"}},
                         "annotations": {"counter": counters}})  # fmt: skip
    p = s.panels[0]
    selected, shown = p.config.annotations.counter
    ok, member = counted(p, selected, 1.0)
    assert (ok.sum(), member.sum()) == (2, 2)  # the hidden flight still counts
    ok, member = counted(p, shown, 1.0)
    assert (ok.sum(), member.sum()) == (1, 1)  # only the flight on screen
    ok, member = counted(p, shown, 1.0, np.array([0.0, 1.0]))  # the frame's own opacity
    assert (ok.sum(), member.sum()) == (1, 1) and member[1]


def test_fleet_clip_frames_equal_standalone_frames(gpu, tmp_path, fleet_file):
    """The clip's frame path (submit, collect) gives the composer's frame."""
    from flight_replay.scene.clip import render_frame_into

    data = scene_data(fleet_file, panel=[{"caption": "one"}, {"caption": "two"}])
    s = load_fleet_scene(tmp_path / "s.toml", data)
    comp = s.renderer(supersample=1.0)
    want = np.array(comp.render(3.0))
    out = np.zeros_like(want)
    render_frame_into(comp, 3.0, None, out)
    assert np.array_equal(out, want)


def test_fleet_scene_renders_a_clip(gpu, tmp_path, fleet_file):
    """The whole clip path on a fleet scene, in this process and in the pool."""
    from flight_replay.scene.clip import render_scene_clip

    data = scene_data(fleet_file)
    data["output"] = {**data.get("output", {}), "start": 1.0, "end": 1.3, "fps": 10}
    s = load_fleet_scene(tmp_path / "s.toml", data)
    for jobs in (1, 2):
        out = tmp_path / f"clip{jobs}.mp4"
        stats = render_scene_clip(s, out, encoder="x264", jobs=jobs)
        assert stats.frames == 3 and out.stat().st_size > 0


def test_listing_points_nested_tables_to_their_own_entries():
    from typer.testing import CliRunner

    from flight_replay.cli import app

    for command in ("fleet", "overlay"):
        out = CliRunner().invoke(app, ["scene", command]).output
        assert "see the source" not in out
        tables = {line.strip() for line in out.splitlines() if line.startswith("[")}
        for line in out.splitlines():
            if "(see [" in line:
                name = line.split("(see ", 1)[1].split(")", 1)[0]
                assert name in tables, (command, name)
    assert 'layout = "(see [tracks.layout])"' in CliRunner().invoke(app, ["scene", "fleet"]).output


def test_legend_end_labels_say_which_end_is_good(tmp_path):
    from flight_replay.scene.fleet.annotate import Annotator

    f = tiny_fleet(tmp_path / "f.npz")
    color = {"by": "channel", "channel": "score", "range": [0.0, 3.0]}
    base = {"tracks": {"file": str(f)}, "fleet": {"color": color}}
    plain = load_fleet_scene(tmp_path / "s.toml", base)
    named = load_fleet_scene(tmp_path / "s.toml", {
        **base, "annotations": {"legend": {"low": "near trim", "high": "diverging"}}})  # fmt: skip
    lg = plain.legends()[0]
    assert Annotator(plain.config.annotations, plain.size, [lg])._ends(lg) == ("0", "3")
    ann = Annotator(named.config.annotations, named.size, named.legends())
    assert ann._ends(named.legends()[0]) == ("0 near trim", "diverging 3")


def test_legend_end_labels_are_drawn(gpu, tmp_path, fleet_file):
    def frame(legend):
        data = scene_data(fleet_file)
        data["annotations"] = {**data["annotations"], "legend": legend}
        s = load_fleet_scene(tmp_path / "s.toml", data)
        return np.array(s.renderer(supersample=1.0).render(2.0))

    plain, named = frame({}), frame({"low": "near trim", "high": "diverging"})
    diff = np.argwhere((plain != named).any(axis=2))
    assert len(diff) > 50
    assert diff[:, 0].min() > plain.shape[0] // 2  # only in the legend, at the bottom


def test_plates_are_glass_or_flat(gpu, tmp_path, fleet_file):
    """[annotations] plate: the flat plate is square to its corner and the
    same on every frame's legend; the glass plates are rounded and carry the
    picture under them, the legend's too (it is drawn on each frame)."""
    from flight_replay.scene.fleet.annotate import COUNTER_W, PAD, Annotator, PanelState

    def frames(plate):
        data = scene_data(fleet_file, output={"size": "960x540"})
        data["annotations"] = {**data["annotations"], "plate": plate}
        s = load_fleet_scene(tmp_path / "s.toml", data)
        r = s.renderer(supersample=1.0)
        return s, np.array(r.render(2.0)).astype(int), np.array(r.render(3.0)).astype(int)

    s, flat, _ = frames("flat")
    _, clear, clear_later = frames("clear")
    _, glass, _ = frames("glass")
    assert (flat != clear).any() and (clear != glass).any()
    ann = s.config.annotations
    h, w = flat.shape[:2]
    u = h / 1080.0
    # The counter's top right corner: inside the flat plate, outside the capsule.
    x = round(w * (1 - ann.safe_area)) - 2
    bare = np.array(load_fleet_scene(tmp_path / "s.toml", scene_data(
        fleet_file, output={"size": "960x540"}, annotations={"show": False},
    )).renderer(supersample=1.0).render(2.0)).astype(int)  # fmt: skip

    def change(img, yy):
        return int(np.abs(img[yy, x] - bare[yy, x]).sum())

    top = Annotator(ann, s.size, s.legends()).header_bottom  # the counter's top, ref px
    y = round(top * u) + 1  # just inside the flat plate's top edge
    assert change(flat, y) > 30
    assert change(clear, y) < change(flat, y) / 3  # the capsule's corner is cut away
    assert COUNTER_W * u > 4 * PAD * u

    # The legend on glass is drawn on each frame, over the moving picture
    # (the flat one once, with the title).
    def static_legends(plate):
        data = scene_data(fleet_file)
        data["annotations"] = {**data["annotations"], "plate": plate}
        scene = load_fleet_scene(tmp_path / "s.toml", data)
        a = Annotator(scene.config.annotations, scene.size, scene.legends())
        drawn = []
        a._legend = lambda *args, **kw: drawn.append(1)
        state = PanelState((0, 0, *scene.size), "", scene.panels[0], None,
                           np.ones(12), np.zeros((12, 3)))  # fmt: skip
        frame = np.zeros((scene.size[1], scene.size[0], 4), np.uint8)
        a.draw(frame, 2.0, 2.0, [state], 20.0)
        a.draw(frame, 3.0, 3.0, [state], 20.0)
        return len(drawn)

    assert static_legends("flat") == 1 and static_legends("clear") == 2
    assert (clear != clear_later).any()


def test_matching_panels_share_a_scale_beside_an_unrelated_panel(tmp_path):
    """A third panel with its own range does not stop the two panels that
    colour one channel automatically from sharing their range."""
    a = np.array([[0.0, 0.5, 1.0], [0.0, 0.2, 9.0]])
    f1 = tiny_fleet(tmp_path / "f1.npz", score=a)
    f2 = tiny_fleet(tmp_path / "f2.npz", score=a * 100)
    color = {"by": "channel", "channel": "score"}

    def scene(*extra):
        panels = [{"tracks": {"file": str(f1)}}, {"tracks": {"file": str(f2)}}, *extra]
        return load_fleet_scene(tmp_path / "s.toml", {
            "tracks": {"file": str(f1)}, "fleet": {"color": color}, "panel": panels})  # fmt: skip

    two = scene()
    shared = {(p.style.low, p.style.high) for p in two.panels}
    assert len(shared) == 1
    three = scene({"fleet": {"color": {"range": [0, 1]}}},
                  {"fleet": {"color": {"channel": "score", "over": "peak"}}})  # fmt: skip
    p0, p1, p2, p3 = three.panels
    assert (p0.style.low, p0.style.high) == (p1.style.low, p1.style.high) == shared.pop()
    assert (p2.style.low, p2.style.high) == (0, 1)
    assert (p3.style.low, p3.style.high) != (p0.style.low, p0.style.high)  # peak: its own group
    lg = three.legends()
    assert len(lg) == 4 and (lg[0].low, lg[0].high) == (lg[1].low, lg[1].high)


def test_command_line_camera_replaces_panel_shots_too(tmp_path):
    from flight_replay.cli import _load_fleet
    from flight_replay.scene.config import Overrides

    f = tiny_fleet(tmp_path / "f.npz")
    (tmp_path / "s.toml").write_text(
        f'[tracks]\nfile = "{f}"\n[[shot]]\ncamera = "follow"\n'
        '[[panel]]\n[[panel.shot]]\ncamera = "orbit"\nrange = 50\n'
        "[[panel]]\n"
    )
    s = _load_fleet(tmp_path / "s.toml", Overrides(camera="top"))
    assert [[sh.camera.name for sh in p.shots] for p in s.panels] == [["top"], ["top"]]
    s = _load_fleet(tmp_path / "s.toml", Overrides(shot={"range": 80.0}))
    orbit, follow = (p.shots[0].camera for p in s.panels)
    assert (orbit.name, follow.name) == ("orbit", "follow")
    assert orbit.range_m == 80.0 and follow.range_m == 80.0


@pytest.mark.parametrize(
    ("shots", "message"),
    [
        ([{"camera": "follow"}, {"start": 9999.0, "camera": "top"}],
         r"panel 2 shot 2 \(shot\[1\]\.from\): 9999 s is not before the end"),
        ([{"camera": "follow"}, {"start": 1.0, "blend": 5.0, "camera": "top"}],
         r"panel 2 shot 2 \(shot\[1\]\.blend\): 5 s is longer than the shot"),
        ([{"camera": "follow", "blend": 0.5}],
         r"panel 2 shot 1 \(shot\[0\]\.blend\): the first shot has nothing to blend from"),
    ],
)  # fmt: skip
def test_every_panels_shots_fit_the_tracks(tmp_path, shots, message):
    f = tiny_fleet(tmp_path / "f.npz")
    with pytest.raises(SceneError, match=message):
        load_fleet_scene(tmp_path / "s.toml", {
            "tracks": {"file": str(f)}, "panel": [{}, {"shot": shots}]})  # fmt: skip
    with pytest.raises(SceneError, match=message.replace("panel 2 ", "panel 1 ")):
        load_fleet_scene(tmp_path / "s.toml", {"tracks": {"file": str(f)}, "shot": shots})


def test_fleet_environment_is_the_scene_default(tmp_path, fleet_file):
    """A fleet scene's [environment] is the pursuit scene's table with the
    same defaults (the meadow palette under the even grid), and the colours
    that read on it: the blue-orange map and a blue bar."""
    from flight_replay.scene.config import EnvironmentConfig

    s = load_fleet_scene(tmp_path / "s.toml", {
        "tracks": {"file": str(fleet_file)},
        "annotations": {"counter": [{"label": "ok", "channel": "score", "below": 1}]}})  # fmt: skip
    assert s.config.environment == EnvironmentConfig()
    assert (s.config.environment.palette, s.config.environment.ground_style) == ("meadow", "grid")
    assert s.config.fleet.color.colormap == "blue-orange"
    assert s.config.annotations.counter[0].color == "#3d9be0"
    assert s.config.annotations.plate == "clear"
    assert s.config.annotations.title.font == "B612-Bold.ttf"
