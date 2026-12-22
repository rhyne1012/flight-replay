"""The view from an aircraft's cockpit, rendered into a small picture of its own.

The camera sits at the aircraft's position and looks along its nose axis
(body x), with the picture's up along body up (-z): the centre of the
picture is where the nose points, as on a HUD whose camera is mounted
straight. A model can mount it elsewhere and turn it (``model.Mount``,
``[models.NAME.view]``): under the fuselage looking down and ahead, say;
the picture's rotation is then the camera's, so a horizon drawn over it
stays true. The aircraft's own model and shadow are hidden unless the
mount keeps them (a camera outside the aircraft); its scoring cone
may stay, seen from its apex as a ring round the nose. The picture shares
the scene (the other aircraft, cones, sky and ground) with the main
camera, so it is made right after the main frame, at the same time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.camera import View

LOOK_AHEAD_M = 100.0  # the point the camera looks at, ahead on the nose axis
VELOCITY_DT_S = 0.05  # half the time over which the velocity is measured from positions


@dataclass(frozen=True)
class CockpitPicture:
    """One cockpit picture and the aircraft's state for the symbols over it."""

    image: np.ndarray  # (H, W, 4) uint8 RGBA
    rotation: np.ndarray  # body to NED (3, 3)
    velocity: np.ndarray  # NED, m/s (3,)
    symbols: str = "hud"  # what is drawn over it: hud | viewfinder | none (the mount's)
    hfov: float = 80.0  # the picture's horizontal field of view, degrees
    # the other aircraft ahead of the camera: (index, x, y, half size), x and half size as
    # shares of the picture's width, y of its height (may lie outside 0..1)
    seen: tuple[tuple[int, float, float, float], ...] = ()


def vertical_fov(hfov_deg: float, aspect: float) -> float:
    """The vertical field of view (degrees) of a pinhole picture ``aspect``
    (width / height) wide with horizontal field of view ``hfov_deg``."""
    return math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) / aspect))


def cockpit_view(position: np.ndarray, rotation: np.ndarray, hfov_deg: float,
                 aspect: float) -> View:  # fmt: skip
    """The camera at ``position`` (NED) on the nose axis of an aircraft with
    body-to-NED ``rotation``: forward along body x, the picture's up along
    body -z."""
    position = np.asarray(position, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    forward, up = rotation[:, 0], -rotation[:, 2]
    return View(position, position + LOOK_AHEAD_M * forward, up, vertical_fov(hfov_deg, aspect))


def seen_from(eye: np.ndarray, looking: np.ndarray, hfov_deg: float, aspect: float,
              others) -> tuple[tuple[int, float, float, float], ...]:  # fmt: skip
    """Where a camera at ``eye`` (NED) with camera-to-NED rotation
    ``looking`` (forward, right, down) and horizontal field of view
    ``hfov_deg`` sees each of ``others`` ((index, NED position, radius in
    metres)): ``CockpitPicture.seen``, for those ahead of the camera."""
    out = []
    tan_h = math.tan(math.radians(hfov_deg) / 2)
    for j, where, radius in others:
        ahead_m, right_m, down_m = looking.T @ (np.asarray(where, dtype=np.float64) - eye)
        if not np.isfinite(ahead_m) or ahead_m <= 0.0:
            continue
        x = 0.5 + right_m / ahead_m / (2 * tan_h)
        y = 0.5 + down_m / ahead_m / (2 * tan_h) * aspect
        out.append((j, float(x), float(y), float(radius / ahead_m / (2 * tan_h))))
    return tuple(out)


class ViewPass:
    """Renders pictures of ``size`` (width, height) of a ``SceneRenderer``'s
    scene from any ``View``, with a renderer and camera of its own: the
    cockpit pictures, and the outside view when it is the small picture."""

    def __init__(self, scene_renderer, size: tuple[int, int], supersample: float = 2.0) -> None:
        import pygfx as gfx

        from flight_replay.scene.readback import Target
        from flight_replay.scene.screen import NEAR_M

        self.owner = scene_renderer
        self.size = (int(size[0]), int(size[1]))
        self._target = Target(self.size)
        self._renderer = gfx.WgpuRenderer(
            self._target.texture, pixel_scale=supersample, enable_stencil=True
        )
        w, h = self.size
        self.camera = gfx.PerspectiveCamera(50, w / h, depth_range=(NEAR_M, 200_000.0))

    def picture(self, view: View, hidden=()) -> np.ndarray:
        """The scene as last placed by the main frame, seen from ``view``,
        with the objects ``hidden`` left out: (H, W, 4) uint8 RGBA. Their
        visibility and the environment's place are restored after."""
        from flight_replay.scene.frames import ned_to_world
        from flight_replay.scene.renderer import point_camera

        r = self.owner
        w, h = self.size
        main_eye = np.asarray(r.camera.local.position, dtype=np.float64)
        point_camera(self.camera, view, w / h)
        r.environment.place(ned_to_world(view.eye))
        hidden = [o for o in hidden if o is not None]
        shown = [o.visible for o in hidden]
        try:
            for o in hidden:
                o.visible = False
            self._renderer.render(r.scene, self.camera)
            self._target.request()
            return self._target.read(None).copy()
        finally:
            for o, v in zip(hidden, shown, strict=True):
                o.visible = v
            r.environment.place(main_eye)


class CockpitPass(ViewPass):
    """Cockpit pictures of ``size`` from a ``SceneRenderer``'s scene."""

    def render(self, i: int, t: float, hfov_deg: float, cone: bool = True) -> CockpitPicture | None:
        """Aircraft ``i``'s cockpit picture at flight time ``t`` (the scene
        already placed for that time by the main frame), or None where the
        aircraft has no position. Without ``cone`` its own cone is hidden too."""
        r = self.owner
        ac = r.aircraft[i]
        ned, rot = ac.poses(np.array([t]), r.origin)
        if not np.isfinite(ned).all() or not np.isfinite(rot).all():
            return None
        w, h = self.size
        mount = ac.model.mount
        eye = ned[0] + rot[0] @ ac.model.eye(ac.scale)
        looking = rot[0] if mount is None else rot[0] @ mount.rotation()
        if mount is not None and mount.fov is not None:
            hfov_deg = mount.fov
        view = cockpit_view(eye, looking, hfov_deg, w / h)
        hidden = []
        if mount is None or not mount.own_model:
            hidden = [ac._mesh, ac._shadow, *(shadow for _, shadow, _ in ac._moving)]
        if not cone and i < len(r.cones):
            hidden.append(r.cones[i].group)
        image = self.picture(view, hidden)
        dt = VELOCITY_DT_S
        ahead, _ = ac.poses(np.array([t + dt]), r.origin)
        behind, _ = ac.poses(np.array([t - dt]), r.origin)
        velocity = (ahead[0] - behind[0]) / (2 * dt)
        if not np.isfinite(velocity).all():
            velocity = np.zeros(3)
        symbols = "hud" if mount is None else mount.symbols
        others = [(j, other.poses(np.array([t]), r.origin)[0][0], other.model.radius * other.scale)
                  for j, other in enumerate(r.aircraft) if j != i]  # fmt: skip
        seen = seen_from(eye, looking, hfov_deg, w / h, others)
        return CockpitPicture(image, np.array(looking), velocity, symbols, hfov_deg, seen)
