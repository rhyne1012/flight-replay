"""The plain runway of [environment.runway]."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from flight_replay.scene.config import EnvironmentConfig, RunwayConfig
from flight_replay.scene.environment import Runway, runway_quads


def test_it_lies_where_it_is_put():
    corners, colors = runway_quads(
        Runway(length=400, width=20, north=10, east=-5, heading=90, markings=False)
    )
    # world axes: x east, y up, z south; it runs east, its left side is north
    assert corners == pytest.approx(
        np.array([[-5, 0, -20], [395, 0, -20], [395, 0, 0], [-5, 0, 0]], float), abs=1e-3
    )
    assert len(colors) == 4


@pytest.mark.parametrize("size", [(3000, 60), (1500, 45), (100, 10), (40, 10)])
def test_markings_stay_on_the_surface(size):
    corners, _ = runway_quads(Runway(length=size[0], width=size[1]))
    north, east = -corners[:, 2], corners[:, 0]
    assert len(corners) > 4 * 13  # surface, edge lines, bars; and the centre line where it is long
    assert north.min() == 0 and north.max() == size[0]
    assert np.abs(east).max() == size[1] / 2


def test_off_by_default_and_checked():
    assert EnvironmentConfig().runway.runway() is None and EnvironmentConfig().runway.text() == []
    with pytest.raises(ValidationError, match="four times"):
        RunwayConfig(show=True, length=100, width=45)


def test_it_is_painted_over_the_ground_and_under_the_shadow(gpu):
    pytest.importorskip("trimesh")
    from flight_replay.scene.camera import Top
    from flight_replay.scene.model import placeholder_model
    from flight_replay.scene.renderer import Aircraft, SceneRenderer
    from tests.test_scene import straight_flight

    def picture(runway):
        ac = Aircraft(straight_flight(), placeholder_model(2.0), trail_s=0, scale=20.0)
        r = SceneRenderer([ac], (0.0, 0.0, 0.0), (320, 180), "clear", Top(), runway=runway)
        return r.render(1.0)[..., :3].astype(int)

    without = picture(None)
    wide = picture(Runway(length=40000, width=9000, north=-20000, markings=False))
    changed = np.abs(wide - without).max(axis=-1) > 12
    assert changed.mean() > 0.6  # the ground
    grey = np.median(wide[changed], axis=0)
    assert np.ptp(grey) < 30
    assert (wide[changed].sum(axis=-1) < 0.8 * grey.sum()).any()  # the shadow on it
