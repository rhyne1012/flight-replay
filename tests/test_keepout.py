"""The framing cameras keep the aircraft from under the cockpit pictures
(``camera.Keepout``, ``[overlay.inset] camera``): geometry only, no GPU.

Every check projects the aircraft with the view the camera returns and
looks where their bounding spheres land in the picture.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from flight_replay.scene.camera import (
    UP,
    Chase,
    Director,
    Fit,
    Fixed,
    Keepout,
    Shot,
    Top,
    Tracks,
    View,
    direction,
    fit_distance,
    keep_in_view,
    tan_needed,
)
from flight_replay.scene.shotcheck import lost_aircraft
from tests.test_scene_camera import circling, straight

ASPECT = 16 / 9
# Two pictures over the bottom corners, as [overlay.inset] puts them (device units, y up).
BOXES = ((-0.92, -0.80, -0.44, -0.29), (0.44, -0.80, 0.92, -0.29))
TIMES = np.arange(0.0, 20.0, 0.25)


def _spheres(view: View, tracks: Tracks, t: float):
    """Centres (A, 2) in device units and half sizes across and up (A,)."""
    pts = tracks.positions(range(len(tracks.keys)), np.array([t]))[:, 0]
    xy, z = view.project(pts, tracks.aspect)
    ry = tracks.radius / (z * math.tan(math.radians(view.fov) / 2))
    return xy, ry / tracks.aspect, ry


def _under(view: View, tracks: Tracks, t: float, boxes=BOXES) -> bool:
    xy, rx, ry = _spheres(view, tracks, t)
    return any(
        x + a > b[0] and x - a < b[2] and y + c > b[1] and y - c < b[3]
        for (x, y), a, c in zip(xy, rx, ry, strict=True)
        for b in boxes
    )


def _lowest(view: View, tracks: Tracks, t: float, idx=None) -> float:
    xy, _, ry = _spheres(view, tracks, t)
    idx = slice(None) if idx is None else idx
    return float(np.min((xy[:, 1] - ry)[idx]))


def _highest(view: View, tracks: Tracks, t: float) -> float:
    xy, _, ry = _spheres(view, tracks, t)
    return float(np.max(xy[:, 1] + ry))


def _pair() -> Tracks:
    """Two aircraft circling apart, so the fit sweeps them across the picture."""
    return Tracks([circling("1", radius=90.0), circling("2", radius=60.0, centre=(40.0, 80.0),
                                                       phase=1.0, alt=130.0)], ASPECT)  # fmt: skip


def test_the_band_lies_above_the_pictures():
    k = Keepout(BOXES, "above")
    assert k.band and not k.corners
    assert k.floor == pytest.approx(-0.29)
    assert k.middle == pytest.approx((1 - 0.29) / 2)
    assert k.half == pytest.approx((1 + 0.29) / 2)
    # pictures reaching above the middle of the frame (a tall frame): their corners only
    tall = Keepout(((-0.9, -0.8, -0.1, 0.2),), "above")
    assert not tall.band and tall.corners and tall.middle == 0.0 and tall.half == 1.0
    assert Keepout(BOXES, "corners").corners and not Keepout(BOXES, "none").corners


@pytest.mark.parametrize("cls", [Fit, Top])
def test_framing_keeps_the_aircraft_above_the_pictures(cls):
    """``above``: the whole bounding spheres inside the band less the margin
    (above the pictures' top edge, under the frame's top), the group in the
    middle of the band; without it they reach lower."""
    tracks = _pair()
    cam = cls(bearing=200, elevation=25) if cls is Fit else cls()
    plain = min(_lowest(cam.view(t, tracks), tracks, t) for t in TIMES)
    k = Keepout(BOXES, "above")
    tracks.keepout = k
    views = [(cam.view(t, tracks), t) for t in TIMES]
    assert min(_lowest(v, tracks, t) for v, t in views) >= k.bottom(0.25) - 1e-6
    assert max(_highest(v, tracks, t) for v, t in views) <= k.top(0.25) + 1e-6
    assert plain < -0.29  # the case is one where it matters
    # the middle of the group's box shows about the middle of the band
    t = 7.0
    v = cam.view(t, tracks)
    xy, _ = v.project(tracks.positions([0, 1], np.array([t]))[:, 0], ASPECT)
    assert abs((xy[:, 1].min() + xy[:, 1].max()) / 2 - (1 - 0.29) / 2) < 0.25


def test_the_band_holds_for_aircraft_at_different_distances():
    """Moving the camera down the picture shifts a near aircraft more than a
    far one: the distance is solved for each, so the near one stays under
    the frame's top (a regression: it showed at 1.07, above the frame)."""
    near = straight("near", start=(-120.0, -40.0), heading_deg=90.0, speed=1.0, alt=160.0)
    far = straight("far", start=(60.0, 30.0), heading_deg=90.0, speed=1.0, alt=100.0)
    tracks = Tracks([near, far], ASPECT)
    k = Keepout(BOXES, "above")
    tracks.keepout = k
    for elevation in (5.0, 25.0, 50.0):
        for bearing in (180.0, 200.0, 250.0):
            v = Fit(bearing=bearing, elevation=elevation, smooth=0.0).view(1.0, tracks)
            assert _highest(v, tracks, 1.0) <= k.top(0.25) + 1e-6
            assert _lowest(v, tracks, 1.0) >= k.bottom(0.25) - 1e-6


def test_no_jump_where_the_ground_stops_the_eye():
    """A low fit whose eye reaches the ground slides along it from the same
    view: the picture changes smoothly as the aircraft sink (a regression:
    the move down the picture was dropped there, a jump of 0.35)."""
    k = Keepout(BOXES, "above")
    ys, grounded = [], []
    for alt in np.arange(2.0, 30.0, 0.05):
        tracks = Tracks([straight("1", start=(0.0, -30.0), speed=0.0, alt=alt),
                         straight("2", start=(0.0, 30.0), speed=0.0, alt=alt)], ASPECT)  # fmt: skip
        tracks.keepout = k
        v = Fit(bearing=180, elevation=3, smooth=0.0).view(0.0, tracks)
        xy, _ = v.project(tracks.positions([0, 1], np.array([0.0]))[:, 0], ASPECT)
        ys.append(xy[:, 1].mean())
        assert v.eye[2] <= -1.0 + 1e-9
        grounded.append(abs(v.eye[2] + 1.0) < 1e-9)
    assert any(grounded) and not all(grounded)  # both sides of the change
    assert np.max(np.abs(np.diff(ys))) < 0.01


def test_the_band_moves_the_camera_without_turning_it():
    """The fit's bearing and height angle are those the shot asks for, so a
    blend into or out of it turns as it did without the pictures."""
    tracks = _pair()
    cam = Fit(bearing=200, elevation=25)
    before = cam.view(5.0, tracks)
    tracks.keepout = Keepout(BOXES, "above")
    after = cam.view(5.0, tracks)
    for v in (before, after):
        d = (v.eye - v.target) / np.linalg.norm(v.eye - v.target)
        assert np.allclose(d, direction(200, 25), atol=1e-9)
    assert not np.allclose(before.target, after.target)


def test_top_keeps_looking_straight_down():
    tracks = _pair()
    tracks.keepout = Keepout(BOXES, "above")
    v = Top().view(5.0, tracks)
    d = (v.eye - v.target) / np.linalg.norm(v.eye - v.target)
    assert np.allclose(d, UP)


@pytest.mark.parametrize("cls", [Fit, Top])
def test_corners_keep_the_aircraft_out_of_the_pictures(cls):
    tracks = _pair()
    cam = cls(bearing=200, elevation=25) if cls is Fit else cls()
    assert any(_under(cam.view(t, tracks), tracks, t) for t in TIMES)
    tracks.keepout = Keepout(BOXES, "corners")
    assert not any(_under(cam.view(t, tracks), tracks, t) for t in TIMES)
    tracks.keepout = Keepout(BOXES, "none")
    assert any(_under(cam.view(t, tracks), tracks, t) for t in TIMES)


def test_fit_distance_corners_exact():
    """One sphere low right of the centre: the distance is the plain one
    where that already clears the box, else just the one that puts the
    sphere on the centre's side of the box's left or top edge plane, by its
    radius, whichever comes first."""
    rng = np.random.default_rng(0)
    away, up = direction(180, 0), UP
    right = np.cross(-away, up)
    t = math.tan(math.radians(20))
    box = (0.3, -0.9, 0.9, -0.2)
    k = Keepout((box,), "corners")

    def clear(p: np.ndarray, d: float) -> bool:
        x, y, z = p @ right, p @ up, d - p @ away
        sx, sy = box[0] * ASPECT * t, -box[3] * t
        return bool((x - sx * z) / math.hypot(1, sx) <= -2.0 + 1e-6
                    or (-y - sy * z) / math.hypot(1, sy) <= -2.0 + 1e-6)  # fmt: skip

    grew = 0
    for _ in range(200):
        x, y, a = rng.uniform(0, 40), rng.uniform(-30, 5), rng.uniform(-20, 20)
        p = x * right + y * up + a * away
        args = (p[None, None], np.zeros((1, 3)), np.array([2.0]), away, up, 0.0, 40, ASPECT)
        plain = fit_distance(*args)[0]
        d = fit_distance(*args, keepout=k)[0]
        assert d >= plain - 1e-9 and clear(p, d)
        if d > plain + 1e-6:
            grew += 1
            assert not clear(p, d - 0.01)
    assert grew > 10


@pytest.mark.parametrize("mode", ["above", "corners"])
def test_fixed_zoom_keeps_them_clear(mode):
    tracks = _pair()
    tracks.keepout = Keepout(BOXES, mode)
    cams = [Fixed(north=-300.0, east=-200.0, height=2.0, zoom=True, fov_max=90.0)]
    cams += [
        Fixed(north=n, east=e, height=2.0, zoom=True, fov_max=fm, margin=0.0)
        for n, e, fm in ((-150.0, -60.0, 100.0), (-60.0, -20.0, 120.0), (10.0, 0.0, 120.0))
    ]
    checked = 0
    for cam in cams:
        for t in TIMES:
            v = cam.view(t, tracks)
            if v.fov >= cam.fov_max - 1e-9:
                continue  # the widest field of view allowed may not be enough
            checked += 1
            assert _highest(v, tracks, t) <= 1.0 + 1e-6
            # the spheres' true edges (not the projected radius) inside the turned view
            need = tan_needed(v, tracks.positions([0, 1], np.array([t]))[:, 0], tracks.radius,
                              ASPECT, cam.margin, tracks.keepout)  # fmt: skip
            assert need <= math.tan(math.radians(v.fov) / 2) * (1 + 1e-6)
            if mode == "above":
                assert _lowest(v, tracks, t) >= -0.29 - 1e-3
            else:
                assert not _under(v, tracks, t)
    assert checked > 2 * len(TIMES)


def test_a_blend_keeps_them_clear():
    """keep_in_view moves the eye back until the kept aircraft are out of the
    pictures as well as in frame."""
    k = Keepout(BOXES, "corners")
    p = np.array([[60.0, 0.0, -60.0]])  # low and right in the picture below
    v = View(np.array([0.0, -20.0, -80.0]), np.array([40.0, -20.0, -80.0]), UP, 50.0)
    tracks = Tracks([straight("1", start=(60.0, 0.0), alt=60.0, speed=0.0, size=2.0)], ASPECT)
    assert _under(v, tracks, 0.0)
    kept = keep_in_view(v, p, np.array([2.0]), np.ones(1), ASPECT, 0.0, keepout=k)
    assert not _under(kept, tracks, 0.0)
    assert np.allclose(kept.target, v.target) and kept.fov == v.fov
    assert keep_in_view(v, p, np.array([2.0]), np.ones(1), ASPECT, 0.0) == v


def test_a_blend_from_a_moved_fit_keeps_them_above():
    """A blend from a fit in the band to a chase and on to a top: every
    aircraft the blend keeps fully is above the pictures throughout."""
    tracks = _pair()
    tracks.keepout = Keepout(BOXES, "above")
    director = Director([Shot(0.0, Fit(bearing=200, elevation=25)),
                         Shot(4.0, Chase(target="1", range=40.0), blend=2.0),
                         Shot(9.0, Top(), blend=2.0)])  # fmt: skip
    checked = 0
    for t in np.arange(4.0, 11.0, 0.1):
        share = director.blending(float(t))
        if share is None:
            continue
        i = director.active(float(t))
        idx, w = director.kept(i, share, tracks)
        full = [j for j, wt in zip(idx, w, strict=True) if wt >= 1.0]
        v = director.view(float(t), tracks)
        assert _lowest(v, tracks, float(t), full) >= -0.29 - 1e-3
        checked += 1
    assert checked > 20


def test_scene_check_says_when_an_aircraft_passes_under_a_picture():
    """With ``camera = "none"`` the framing ignores the pictures and the check
    names the time ranges; with ``corners`` there are none."""
    tracks = Tracks([straight("1", start=(0.0, -40.0), heading_deg=0.0),
                     straight("2", start=(0.0, 40.0), heading_deg=0.0)], ASPECT)  # fmt: skip
    boxes = ((0.05, -0.95, 0.95, 0.5),)  # the right half, nearly all of it
    director = Director([Shot(0.0, Fit(bearing=180, elevation=10, margin=0.1))])
    tracks.keepout = Keepout(boxes, "none")
    found = lost_aircraft(director, tracks, (1600, 900), 0.0, 4.0)
    under = [x for x in found if x.kind == "under a cockpit picture"]
    assert under and {x.key for x in under} == {"2"}
    assert under[0].start == 0.0 and under[0].end == pytest.approx(4.0)
    tracks.keepout = Keepout(boxes, "corners")
    found = lost_aircraft(director, tracks, (1600, 900), 0.0, 4.0)
    assert not [x for x in found if x.kind == "under a cockpit picture"]


def test_the_overlay_gives_its_pictures_to_the_cameras():
    """``Overlay.camera_keepout``: the pictures with their gap, in device
    units, in the mode the scene file asks for; None without pictures."""
    from flight_replay.scene.overlay.config import OverlayConfig
    from tests.test_overlay import pursuit_scene

    ov = pursuit_scene(OverlayConfig.model_validate({"inset": {"show": True}}))[1]
    k = ov.camera_keepout()
    assert k.mode == "above" and len(k.boxes) == 2
    w, h = ov.size[0] / ov.u, ov.size[1] / ov.u
    for (_, b, _), d in zip(ov.insets.boxes, k.boxes, strict=True):
        assert d[0] < 2 * b[0] / w - 1 < 2 * b[2] / w - 1 < d[2]
        assert d[1] < 1 - 2 * b[3] / h < 1 - 2 * b[1] / h < d[3]
    assert k.boxes[0][2] < 0 < k.boxes[1][0] and k.floor < 0
    asked = OverlayConfig.model_validate({"inset": {"show": True, "camera": "corners"}})
    corners = pursuit_scene(asked)[1]
    assert corners.camera_keepout().mode == "corners"
    assert pursuit_scene()[1].camera_keepout() is None


def test_a_scene_with_pictures_keeps_its_cameras_off_them(tmp_path: Path):
    pytest.importorskip("trimesh")
    from flight_replay.scene.config import load_scene
    from tests.test_scene_config import write_acmi

    write_acmi(tmp_path / "game.acmi")
    base = 'input = "game.acmi"\n[[aircraft]]\nobject = "103"\nshow = false\n[overlay]\n'
    (tmp_path / "s.toml").write_text(base + "[overlay.inset]\nshow = true\n")
    s = load_scene(tmp_path / "s.toml")
    ov = s.overlay(None)
    assert ov.projector.tracks.keepout == ov.camera_keepout() == s.camera_keepout()
    assert s.camera_keepout().mode == "above"
    (tmp_path / "s.toml").write_text(base)
    s = load_scene(tmp_path / "s.toml")
    assert s.camera_keepout() is None and s.overlay(None).projector.tracks.keepout is None
