"""Reference images of the overlay over the 3D scene, and frame = clip frame.

The synthetic pursuit game of tests/test_overlay.py rendered on the GPU with its
overlay. The overlay itself is drawn on the CPU (skia) and is the same on
every adapter; the 3D frame under it differs a little between GPUs, so the
comparison is the scene references' (``compare``: colours averaged over
squares). References are made on an NVIDIA GPU and must pass on llvmpipe:

    FLIGHT_REPLAY_UPDATE_REFERENCE=1 WGPUPY_WGPU_ADAPTER_NAME=NVIDIA \\
        uv run pytest tests/test_overlay_reference.py
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pygfx")
pytest.importorskip("trimesh")

from flight_replay.scene.overlay.config import OverlayConfig
from tests.reference_images import REFERENCE, reference_or_update, write_diff
from tests.test_overlay import pursuit_scene
from tests.test_scene_reference import compare

OVERLAY_REFERENCE = REFERENCE / "overlay"
SIZE = (640, 360)
# A zone long enough for the synthetic pursuit game to score: A scores on B from about 6.4 s.
SCORING = {"max_range": 150.0, "half_angle": 12.0}
TITLE = {"text": "Synthetic pursuit game 合成", "subtitle": "two circles · seed 0"}

# The look of 0.5 without the strip: data blocks with their rows, range on the line in metres,
# flat plates and the plain marker square.
BARLOW = "BarlowSemiCondensed-Medium.ttf"
# The overlay's look until 0.11 (docs/SCENE.md, "The overlay's look"): capitals, the title and
# clock in Barlow, tags on plates with a tab of the colour, a plate per aircraft in the strip,
# the tempo tab, a tab and a glass rim on each cockpit picture.
LOOK_0_11 = {
    "case": "caps",
    "clock": {"font": BARLOW},
    "tempo": {"readout_style": "tab"},
}
TITLE_0_11 = {**TITLE, "font": BARLOW, "subtitle_font": BARLOW}
TAG_0_11 = {"backing": "plate", "identity": "tab"}
INSET_0_11 = {"name": "tab", "frame": "glass"}

AS_IN_0_5 = {
    **LOOK_0_11,
    "units": "aviation",
    "trail": {"style": "dots", "plates": "cut"},
    "label": {"style": "block"},
    "strip": {"show": False},
    "range_unit": "m",
    "plate": "flat",
    "marker": {"style": "square"},
}

# The defaults of 0.6 to 0.11: the callsign in the tag, four values a panel in kt and ft with
# m/s and m under them, history dots.
AS_IN_0_11 = {
    **LOOK_0_11,
    "units": "aviation",
    "label": {"callsign": True, **TAG_0_11},
    "strip": {"rows": ["speed", "height", "g", "off_angle"], "layout": "panels"},
    "trail": {"style": "dots", "plates": "cut"},
}

SHOTS = {
    # The defaults (2026-12-24): Score on a capsule of glass at each aircraft, stained with
    # the aircraft's colour at the end beside it; speed and height in m/s and m with kt and
    # ft under them on one bar stained at its ends; line trails; B612 throughout.
    "default-scoring": (7.2, {"title": TITLE, "scoring": SCORING}),
    "default-apart": (3.0, {"title": TITLE, "scoring": SCORING}),
    # and its cockpit pictures: in the bottom corners beside the bar, an edge in each colour.
    "default-insets": (7.2, {"title": TITLE, "scoring": SCORING, "inset": {"show": True}}),
    # Two values of one aircraft and their curves in the bar's place, with marks.
    "default-curves": (
        7.2,
        {
            "title": TITLE,
            "strip": {"show": False},
            "curves": {
                "show": True,
                "channels": ["alt.amsl", "heading"],
                "names": ["ONE VALUE", "ANOTHER"],
                "unit": "m",
                "second_unit": "ft",
                "second_scale": 3.28084,
                "zero": 2.0,
                "marks": [{"at": 2.0, "text": "one mark"}, {"at": 9.0, "text": "a later one"}],
            },
        },
    ),
    # The look chosen on 2026-12-13 (corner brackets 2026-12-14, light glass 2026-12-15), the
    # default until 0.11: tags with the callsign, the strip in kt and ft, history dots.
    "tag-scoring": (7.2, {"title": TITLE_0_11, "scoring": SCORING, **AS_IN_0_11}),
    "tag-apart": (3.0, {"title": TITLE_0_11, "scoring": SCORING, **AS_IN_0_11}),
    # The darker glass plates of 0.6.1 to 0.9 (kept as plate = "glass"; light glass is the default
    # since 2026-12-15).
    "tag-glass": (
        7.2,
        {"title": TITLE_0_11, "scoring": SCORING, "plate": "glass", **AS_IN_0_11},
    ),
    # The cockpit pictures over the strip's panels (2026-12-14): 80 degrees, lean symbols, the
    # own cone as a ring round the nose, glass edge.
    "tag-insets": (
        7.2,
        {
            "title": TITLE_0_11,
            "scoring": SCORING,
            "inset": {"show": True, **INSET_0_11},
            **AS_IN_0_11,
        },
    ),
    # The look of 0.5: data blocks, plate readout.
    "block-scoring": (7.2, {"title": TITLE_0_11, "scoring": SCORING, **AS_IN_0_5}),
    "block-apart": (3.0, {"title": TITLE_0_11, "scoring": SCORING, **AS_IN_0_5}),
    # The variants kept: outlined labels and readout, plate title and clock, outlined line trail.
    "outline-variants": (
        7.2,
        {
            "title": {**TITLE, "style": "plate"},
            "clock": {"style": "plate"},
            "label": {"style": "outline"},
            "line_of_sight": {"style": "outline"},
            "trail": {"style": "line"},
            "scoring": SCORING,
            "strip": {"show": False},
            "units": "aviation",
            "range_unit": "m",
            "case": "caps",
        },
    ),
    "chip-ribbon": (
        7.2,
        {
            "title": {**TITLE, "style": "outline"},
            "clock": {"style": "outline"},
            "label": {"style": "chip"},
            "trail": {"style": "ribbon"},
            "scoring": SCORING,
            "strip": {"show": False},
            "units": "aviation",
            "range_unit": "m",
        },
    ),
}


def scene(options: dict):
    from flight_replay.scene.camera import Director, Fit
    from flight_replay.scene.overlay import Overlay
    from flight_replay.scene.renderer import SceneRenderer

    config = OverlayConfig.model_validate(options)
    aircraft, ov = pursuit_scene(config, SIZE)
    if config.trail.style != "3d":
        for ac in aircraft:
            ac.trail_s = 0.0
    director = Director.single(Fit(bearing=200.0, elevation=60.0, margin=0.45))
    renderer = SceneRenderer(aircraft, (0.0, 0.0, 0.0), SIZE, "clear", director)
    flights = [ac.flight for ac in aircraft]
    overlay = Overlay(config, ov.members, renderer.projector, flights, ov.duration)
    return renderer, overlay


@pytest.mark.parametrize("name", list(SHOTS))
def test_overlay_reference_image(gpu, name):
    from flight_replay.scene.clip import render_frame

    t, options = SHOTS[name]
    renderer, overlay = scene(options)
    actual = render_frame(renderer, t, overlay).copy()
    expected = reference_or_update(name, OVERLAY_REFERENCE / f"{name}.png", actual)
    if expected is None:
        return
    c = compare(expected, actual)
    if not c.ok:
        out = write_diff(f"overlay-{name}", expected, actual, c.changed_pixels(actual.shape))
        pytest.fail(
            f"{name} on {gpu}: {c.describe()}; see {out}. "
            "If the change is intended, regenerate with FLIGHT_REPLAY_UPDATE_REFERENCE=1."
        )


def test_frame_equals_the_clip_frame(gpu):
    """``scene frame --at T`` draws what the clip draws at T: the same
    function on a fresh renderer and overlay gives the same pixels as the
    clip's frame made after all those before it."""
    from flight_replay.scene.clip import frame_times, render_frame

    options = {"title": TITLE, "scoring": SCORING}
    renderer, overlay = scene(options)
    times = frame_times(6.0, 7.5, 10, 1.0)
    clip = [render_frame(renderer, float(t), overlay).copy() for t in times]
    for k in (11, 3):
        renderer2, overlay2 = scene(options)
        single = render_frame(renderer2, float(times[k]), overlay2)
        assert np.array_equal(single, clip[k])


def test_cockpit_pictures_reuse_their_pass_and_hide_the_own_aircraft(gpu):
    """The cockpit pictures are made by one pass kept for the whole clip, of
    the inset's size; the aircraft's own model is hidden only while its
    picture is made."""
    from flight_replay.scene.clip import cockpit_pictures, render_frame

    renderer, overlay = scene({"title": TITLE, "scoring": SCORING, "inset": {"show": True}})
    render_frame(renderer, 7.0, overlay)
    first = renderer._cockpit
    pictures = cockpit_pictures(renderer, overlay, 7.1)
    assert renderer._cockpit is first and set(pictures) == {0, 1}
    w, h = overlay.insets.size(overlay.u)
    for pic in pictures.values():
        assert pic.image.shape == (h, w, 4) and pic.image[..., :3].std() > 5
    assert all(ac._mesh.visible for ac in renderer.aircraft)


def test_no_costly_objects_made_per_frame(gpu, monkeypatch):
    """A clip's frames reuse what is costly to make: the trail layer (a
    frame's worth of pixels), the coverage pass, the readback buffers. Only
    the first frame makes them."""
    from flight_replay.hud import draw
    from flight_replay.scene import readback, screen
    from flight_replay.scene.clip import frame_times, render_frame_into

    made = {"layer": 0, "coverage": 0, "target": 0}

    def counting(cls, key):
        init = cls.__init__

        def counted(self, *a, **k):
            made[key] += 1
            init(self, *a, **k)

        monkeypatch.setattr(cls, "__init__", counted)

    counting(draw.Layer, "layer")
    counting(screen.CoveragePass, "coverage")
    counting(readback.Target, "target")
    renderer, overlay = scene({"title": TITLE, "scoring": SCORING})
    out = np.zeros((*renderer.size[::-1], 4), np.uint8)
    times = frame_times(6.0, 7.5, 10, 1.0)
    render_frame_into(renderer, float(times[0]), overlay, out)
    first = dict(made)
    assert first["layer"] == 1 and first["coverage"] == 1
    buffers = renderer._target._buffer
    for t in times[1:]:
        render_frame_into(renderer, float(t), overlay, out)
    assert made == first
    assert renderer._target._buffer is buffers
