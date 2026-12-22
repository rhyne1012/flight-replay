"""The cockpit camera and the rotation it hands the HUD symbols."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.hud.projection import dcm_to_quat, euler_to_dcm, quat_to_dcm
from flight_replay.scene.cockpit import cockpit_view, vertical_fov


def test_vertical_fov_of_a_wide_picture():
    assert vertical_fov(80.0, 16 / 9) == pytest.approx(50.6, abs=0.1)
    assert vertical_fov(90.0, 1.0) == pytest.approx(90.0)


@pytest.mark.parametrize(
    "roll, pitch, yaw", [(0, 0, 0), (30, 10, 45), (-120, -40, 200), (179, 80, -90), (90, -85, 10)]
)
def test_cockpit_view_centre_is_the_nose_axis(roll, pitch, yaw):
    """The picture's centre is the body x axis and its up is body up (-z),
    as on a HUD whose camera is mounted straight."""
    r = euler_to_dcm(*np.radians([roll, pitch, yaw]))
    pos = np.array([10.0, -5.0, -100.0])
    view = cockpit_view(pos, r, 80.0, 16 / 9)
    xy, z = view.project(pos + 30.0 * r[:, 0], 16 / 9)
    assert np.allclose(xy, 0.0, atol=1e-9) and z[0] > 0
    up, _ = view.project(pos + 30.0 * r[:, 0] - 3.0 * r[:, 2], 16 / 9)
    assert abs(up[0, 0]) < 1e-9 and up[0, 1] > 0  # straight up the picture
    right, _ = view.project(pos + 30.0 * r[:, 0] + 3.0 * r[:, 1], 16 / 9)
    assert right[0, 0] > 0 and abs(right[0, 1]) < 1e-9
    assert view.fov == pytest.approx(vertical_fov(80.0, 16 / 9))


def test_dcm_to_quat_inverts_quat_to_dcm():
    rng = np.random.default_rng(0)
    for q in [*rng.normal(size=(200, 4)), [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]:
        q = np.asarray(q, float) / np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        back = dcm_to_quat(quat_to_dcm(q))
        assert np.allclose(back, q, atol=1e-9) or np.allclose(back, -q, atol=1e-9)


def test_mount_turns_the_camera_from_the_nose_axis():
    """[models.NAME.view]: yaw to the right, then pitch up, in body axes."""
    from flight_replay.scene.model import Mount

    assert np.allclose(Mount().rotation(), np.eye(3))
    down = Mount(pitch=-30.0).rotation()[:, 0]  # the camera's forward axis in body FRD
    assert np.allclose(down, [np.cos(np.radians(30)), 0.0, np.sin(np.radians(30))])  # z is down
    left = Mount(yaw=-90.0).rotation()
    assert np.allclose(left[:, 0], [0.0, -1.0, 0.0]) and np.allclose(left[:, 2], [0.0, 0.0, 1.0])
    both = Mount(pitch=-90.0, yaw=45.0).rotation()
    assert np.allclose(both[:, 0], [0.0, 0.0, 1.0])  # straight down whatever the yaw


def test_mount_position_is_measured_from_the_origin():
    pytest.importorskip("trimesh")
    import dataclasses

    from flight_replay.scene.model import Mount, placeholder_model

    model = placeholder_model(2.0, origin=(0.1, 0.0, 0.0))  # nose +x, up +z
    assert np.allclose(model.eye(), 0.0)
    aft_low = dataclasses.replace(model, mount=Mount(np.array([-0.4, 0.2, -0.3])))
    # 0.5 m behind the origin, 0.2 m to one side, 0.3 m below (body z is down)
    eye = aft_low.eye(scale=2.0)
    assert eye[0] == pytest.approx(-1.0) and abs(eye[1]) == pytest.approx(0.4)
    assert eye[2] == pytest.approx(0.6)


def test_seen_from_places_the_other_aircraft_in_the_picture():
    """Ahead on the axis is the centre; to the right and below move right
    and down; behind the camera is left out."""
    from flight_replay.scene.cockpit import seen_from

    eye, looking = np.zeros(3), np.eye(3)  # looking north, level
    others = [
        (1, [100.0, 0.0, 0.0], 5.0),
        (2, [100.0, 50.0, 20.0], 5.0),
        (3, [-10.0, 0.0, 0.0], 5.0),
    ]
    seen = seen_from(eye, looking, 90.0, 2.0, others)
    assert [j for j, *_ in seen] == [1, 2]
    (_, x, y, half), (_, x2, y2, _) = seen
    assert (x, y) == pytest.approx((0.5, 0.5)) and half == pytest.approx(0.025)
    assert x2 == pytest.approx(0.75) and y2 == pytest.approx(0.7)
