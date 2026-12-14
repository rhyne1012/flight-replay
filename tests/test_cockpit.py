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
