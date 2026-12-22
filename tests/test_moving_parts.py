"""Model parts that turn about a hinge line, driven by a channel
([[models.NAME.moving]]): the joint's matrix, the loader's checks, the scene
file's table, and a rendered wing that turns with the data."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")

from flight_replay.scene.config import SceneError, load_scene
from flight_replay.scene.model import Joint, load_model


def write_model(path: Path) -> Path:
    """A body 2 m long (x) and a wing 2 m wide (y) on top of it, as two
    named parts; nose +x, up +z."""
    import trimesh
    from trimesh.creation import box

    body = box((2.0, 0.2, 0.2))
    wing = box((0.3, 2.0, 0.04))
    wing.apply_translation((0.0, 0.0, 0.12))
    scene = trimesh.Scene()
    scene.add_geometry(body, node_name="body", geom_name="body")
    scene.add_geometry(wing, node_name="wing", geom_name="wing")
    scene.export(str(path))
    return path


def write_acmi(path: Path, angle=lambda t: 90.0 - 45.0 * t) -> Path:
    """One aircraft flying north at 60 m for 2 s, with WingAngle from 90 to 0."""
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        "0,ReferenceLongitude=20.0",
        "0,ReferenceLatitude=10.0",
    ]
    for i in range(21):
        t = i / 10
        lines.append(f"#{t:.1f}")
        first = ",Name=A,Color=Blue" if i == 0 else ""
        pose = f"0.0000000|{t * 1e-4:.7f}|60.0|0.0|0.0|0.0"
        lines.append(f"101,T={pose},WingAngle={angle(t):.2f}{first}")
    path.write_text("\n".join(lines) + "\n")
    return path


SCENE = """
input = "a.acmi"
[output]
size = "320x320"
[environment]
shadow = {shadow}
[models.m]
file = "m.glb"
origin = [0, 0, 0]
[[models.m.moving]]
parts = ["wing"]
pivot = [0.0, 0.0, 0.0]
axis = [0, 0, 1]
channel = "user.WingAngle"
[aircraft_defaults]
model = "m"
trail = 0
[[shot]]
from = 0.0
camera = "orbit"
target = "101"
range = 12
bearing = 0
elevation = 89.9
fov = 30
"""


def _scene(tmp_path: Path, text: str = SCENE, shadow: float = 0.0):
    write_model(tmp_path / "m.glb")
    write_acmi(tmp_path / "a.acmi")
    path = tmp_path / "s.toml"
    path.write_text(text.replace("{shadow}", str(shadow)))
    return load_scene(path)


def test_joint_turns_about_its_hinge_line():
    j = Joint(("wing",), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), "user.X", 2.0, 10.0)
    assert j.angle(40.0) == pytest.approx(math.radians(90.0))
    assert j.angle(float("nan")) == pytest.approx(math.radians(10.0))  # no value: the offset
    origin = np.array([0.5, 0.0, 0.0])  # vertices are given from the model's origin
    m = j.matrix(math.radians(90.0), origin)
    pivot = np.array([0.5, 0.0, 0.0, 1.0])
    assert np.allclose(m @ pivot, pivot)  # a point on the hinge line stays
    # 1 m ahead of the pivot goes 1 m to +y (right-hand rule about +z).
    assert np.allclose(m @ np.array([1.5, 0.0, 0.3, 1.0]), [0.5, 1.0, 0.3, 1.0])
    assert np.allclose(j.matrix(0.0, origin), np.eye(4))


def test_loader_splits_the_parts_and_checks_names(tmp_path):
    path = write_model(tmp_path / "m.glb")
    joint = Joint(("wing",), np.zeros(3), np.array([0.0, 0.0, 5.0]), "user.WingAngle")
    model = load_model(path, origin=(0.0, 0.0, 0.0), joints=(joint,))
    assert np.allclose(model.joints[0].axis, [0.0, 0.0, 1.0])  # made unit
    fixed, turning = model.split()
    assert fixed.name == "body" and [p.name for p in turning] == ["wing"]
    rigid = load_model(path, origin=(0.0, 0.0, 0.0))
    assert rigid.split()[1] == [] and len(rigid.split()[0].indices) == model.triangles
    # The radius holds the wing at any angle: here its tips stay 1 m out.
    assert model.radius >= rigid.radius
    with pytest.raises(ValueError, match="'flap' is not in the file; its parts are: "):
        load_model(path, joints=(Joint(("flap",), np.zeros(3), np.ones(3), "user.F"),))
    with pytest.raises(ValueError, match="moved by two entries"):
        load_model(path, joints=(joint, joint))


def test_scene_file_table(tmp_path):
    s = _scene(tmp_path)
    m = s.config.models["m"].moving[0]
    assert m.parts == ["wing"] and m.channel == "user.WingAngle" and m.gain == 1.0
    model = s.load_models()["m"]
    assert model.joints[0].parts == ("wing",)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (('file = "m.glb"\norigin = [0, 0, 0]', "span = 2"), "moving describe a model file"),
        (("axis = [0, 0, 1]", "axis = [0, 0, 0]"), "axis must not be [0, 0, 0]"),
        (('parts = ["wing"]', "parts = []"), "models.m.moving[0].parts"),
        (('parts = ["wing"]', 'parts = ["wnig"]'), "'wnig' is not in the file"),
    ],
)
def test_scene_file_errors(tmp_path, change, expected):
    text = SCENE.replace(*change)
    with pytest.raises(SceneError) as e:
        _scene(tmp_path, text).load_models()
    assert expected in str(e.value)


def _width_height(renderer, t):
    renderer.render(t)
    ys, xs = np.nonzero(renderer.coverage() > 127)
    return np.ptp(xs) + 1, np.ptp(ys) + 1


def test_wing_turns_with_the_channel(gpu, tmp_path):
    pytest.importorskip("pygfx")
    r = _scene(tmp_path).renderer(supersample=1.0)
    # From above, flying north (up the picture): the body is 2 m tall in the
    # picture at every angle; the wing is along the body at 90 deg, across at 0.
    stowed, half, open_ = (_width_height(r, t) for t in (0.0, 1.0, 2.0))
    assert stowed[1] == pytest.approx(open_[1], abs=3)
    assert stowed[0] < 0.25 * stowed[1]  # 0.3 m wide against 2 m long
    assert open_[0] == pytest.approx(open_[1], abs=3)  # 2 m wing, 2 m body
    assert stowed[0] < half[0] < open_[0]
    assert half[0] == pytest.approx(open_[0] * math.cos(math.radians(45)), rel=0.2)


def test_turning_part_has_its_own_shadow(gpu, tmp_path):
    pytest.importorskip("pygfx")
    r = _scene(tmp_path, shadow=0.5).renderer(supersample=1.0)
    ac = r.aircraft[0]
    ((mesh, shadow, _joint),) = ac._moving
    assert ac._shadow is not None and shadow is not None
    r.render(0.0)
    at_90 = np.array(shadow.children[0].local.matrix)
    assert shadow.visible
    assert np.allclose(mesh.local.matrix[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)
    r.render(2.0)
    assert np.allclose(mesh.local.matrix, np.eye(4), atol=1e-6)
    # The shadow follows the wing's turn, not only the aircraft's position.
    assert not np.allclose(np.array(shadow.children[0].local.matrix)[:3, :3], at_90[:3, :3])


def test_view_mount_table(tmp_path):
    text = SCENE.replace(
        "[aircraft_defaults]",
        "[models.m.view]\nposition = [0.5, 0.0, -0.2]\npitch = -30\nown_model = true\n"
        "[aircraft_defaults]",
    )
    mount = _scene(tmp_path, text).load_models()["m"].mount
    assert np.allclose(mount.position, [0.5, 0.0, -0.2])
    assert (mount.pitch, mount.yaw, mount.own_model) == (-30.0, 0.0, True)
    assert mount.symbols == "hud"
    marked = text.replace("own_model = true", 'own_model = true\nsymbols = "viewfinder"')
    wide = (
        _scene(tmp_path, marked.replace("pitch = -30", "pitch = -30\nfov = 120"))
        .load_models()["m"]
        .mount
    )
    assert (wide.symbols, wide.fov) == ("viewfinder", 120.0) and mount.fov is None
    assert _scene(tmp_path).load_models()["m"].mount is None
    with pytest.raises(SceneError, match=r"models\.m\.view\.pitch"):
        _scene(tmp_path, text.replace("pitch = -30", "pitch = -120"))
