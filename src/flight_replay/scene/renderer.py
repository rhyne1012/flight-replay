"""Builds the 3D scene and renders it for one flight time.

Rendering is offscreen on the GPU (pygfx on wgpu); no window or display is
needed. ``SceneRenderer.render(t)`` returns the frame as an RGBA array.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from flight_replay.hud.background import Palette
from flight_replay.scene.camera import CameraMode, Director, Orbit, Subject, Tracks, View
from flight_replay.scene.environment import Environment
from flight_replay.scene.frames import flight_poses, ned_to_world, object_matrix
from flight_replay.scene.model import Model
from flight_replay.scene.readback import Target
from flight_replay.scene.screen import NEAR_M, CoveragePass, Projector, camera_view
from flight_replay.scene.shadow import GroundShadows
from flight_replay.timeline import FlightData

TRAIL_POINTS = 240
POSES_KEPT = 8  # single-time poses kept per aircraft


@dataclass
class Aircraft:
    """One aircraft of the scene.

    ``scale`` enlarges the model on screen without changing the flight path:
    a 2 m aircraft seen from 100 m is a few pixels wide at true size.
    """

    flight: FlightData
    model: Model
    name: str = ""
    key: str = ""  # how cameras name it: the ACMI id (default: its place in the list)
    color: str = "#2f7bd6"
    scale: float = 1.0
    trail_s: float = 10.0
    trail_width: float = 3.0
    interpolation: str = "smooth"  # poses between samples: smooth or linear (scene/poses.py)
    _mesh: object = field(default=None, repr=False)
    _trail: object = field(default=None, repr=False)
    _shadow: object = field(default=None, repr=False)
    _moving: list = field(default_factory=list, repr=False)  # (mesh, its shadow, joint)
    _pose_at: dict = field(default_factory=dict, repr=False)

    def poses(self, times: np.ndarray, origin) -> tuple[np.ndarray, np.ndarray]:
        """Position NED (N, 3) and body-to-earth rotation (N, 3, 3); NaN = no data.

        The pose at a single time is kept (read-only) for the next few
        calls: a frame asks for it from the renderer, the cones, the shadow
        and the overlay."""
        times = np.asarray(times, dtype=np.float64)
        if times.shape != (1,):
            return flight_poses(self.flight, times, origin, self.interpolation)
        key = (float(times[0]), tuple(origin))
        pose = self._pose_at.get(key)
        if pose is None:
            if len(self._pose_at) >= POSES_KEPT:
                self._pose_at.clear()
            pose = flight_poses(self.flight, times, origin, self.interpolation)
            for a in pose:
                a.flags.writeable = False
            self._pose_at[key] = pose
        return pose

    def subject(self, origin, key: str) -> Subject:
        """The aircraft as the camera sees it: poses, drawn size, time span."""
        t = self.flight["lat"].t if self.flight.has("lat") else np.array([0.0])
        return Subject(
            self.key or key,
            lambda times: self.poses(times, origin),
            self.model.radius * self.scale,
            (float(t[0]), float(t[-1])),
        )


class GpuError(ValueError):
    """No graphics adapter the scene can render on."""


def _gpu_help(cause: Exception) -> str:
    import wgpu

    try:
        found = "; ".join(a.summary for a in wgpu.gpu.enumerate_adapters_sync()) or "none"
    except Exception:
        found = "none"
    return (
        f"the 3D scene could not start on a graphics adapter ({cause}). It needs Vulkan, "
        f"Metal or DX12; an OpenGL adapter lacks features it uses. Adapters found: {found}. "
        "Set WGPUPY_WGPU_ADAPTER_NAME to part of the name of the one to use (for "
        "example NVIDIA, or llvmpipe for Mesa's software Vulkan driver)."
    )


def library_fov(vertical_deg: float, camera_aspect: float, view_aspect: float) -> float:
    """The library's ``fov`` value that gives this vertical field of view.

    pygfx 0.18 (``PerspectiveCamera._update_projection_matrix``) spreads its
    ``fov`` over the mean of width and height: with ``a`` the camera's
    ``aspect``, the frustum's height at the near plane ``n`` is
    ``4 n tan(fov / 2) / (1 + a)``, and when ``a`` is not below the view's
    aspect ``A`` the height grows by ``a / A`` (the width grows instead when
    ``a < A``). So ``tan(v / 2) = 2 tan(fov / 2) / (1 + a) * max(a / A, 1)``.
    """
    a, big = camera_aspect, camera_aspect / view_aspect
    t = np.tan(np.radians(vertical_deg) / 2) * (1 + a) / 2 / max(big, 1.0)
    return float(np.degrees(2 * np.arctan(t)))


def point_camera(camera, view: View, aspect: float) -> None:
    """Place a pygfx ``camera`` as ``view`` says, for a picture ``aspect``
    (width / height) wide."""
    camera.local.position = tuple(ned_to_world(view.eye))
    # The picture's up, square to the line of sight: never along it, so
    # looking straight down has a defined orientation.
    camera.world.reference_up = tuple(ned_to_world(view.basis()[2]))
    camera.look_at(tuple(ned_to_world(view.target)))
    camera.fov = library_fov(view.fov, camera.aspect, aspect)


class SceneRenderer:
    """``origin`` is (lat, lon, ground altitude): the world's zero point.

    The sun stands at ``sun_azimuth`` (degrees from north, clockwise) and
    ``sun_elevation`` (degrees above the horizon); it lights the aircraft and
    casts their shadows on the ground. ``shadow_strength`` is the share of
    light a shadow takes from the ground (0 switches shadows off);
    ``shadow_softness`` is the sun's angular radius in degrees, which blurs
    the shadow's edge more the higher the aircraft (0 = hard edge).

    ``camera`` is one camera mode for the whole time, or a ``Director`` with
    shots (default: ``Orbit()``).

    ``ground`` is the ground's look, ``fields`` or ``grid`` (with ``grid``,
    an ``environment.Grid``); ``runway`` an ``environment.Runway`` or None.
    """

    def __init__(
        self,
        aircraft: list[Aircraft],
        origin: tuple[float, float, float],
        size: tuple[int, int] = (1920, 1080),
        palette: str | Palette = "clear",
        camera: CameraMode | Director | None = None,
        supersample: float = 2.0,
        sun_azimuth: float = 222.0,
        sun_elevation: float = 53.2,
        shadow_strength: float = 0.65,
        shadow_softness: float = 0.25,
        ground: str = "fields",
        grid=None,
        runway=None,
    ) -> None:
        import pygfx as gfx

        self._gfx = gfx
        self.aircraft = aircraft
        self.origin = origin
        self.size = size
        self.director = (
            camera if isinstance(camera, Director) else Director.single(camera or Orbit())
        )
        self.tracks = Tracks(
            [ac.subject(origin, str(i)) for i, ac in enumerate(aircraft)], size[0] / size[1]
        )
        # Called with the flight time at the end of every update, once the
        # aircraft and the camera are placed: extra scene objects (scoring
        # cones) follow the frame here.
        self.updaters: list[Callable[[float], None]] = []
        # The scoring cones, one per aircraft, when attach_cones gave them
        # (a cockpit picture hides the aircraft's own cone).
        self.cones: list = []
        self._last_view: tuple[float, View] | None = None
        self._target = Target(size)
        try:
            # The shadows need a stencil buffer.
            self._renderer = gfx.WgpuRenderer(
                self._target.texture, pixel_scale=supersample, enable_stencil=True
            )
        except Exception as e:
            raise GpuError(_gpu_help(e)) from e
        self.scene = gfx.Scene()
        self.environment = Environment(palette, ground, grid, runway)
        self.scene.add(*self.environment.objects)
        self.scene.add(gfx.AmbientLight(intensity=0.55))
        self.shadows = GroundShadows(sun_azimuth, sun_elevation, shadow_strength, shadow_softness)
        sun = gfx.DirectionalLight(intensity=2.2)
        sun.local.position = self.shadows.sun * 1000.0  # it shines towards the world origin
        self.scene.add(sun)
        self.camera = gfx.PerspectiveCamera(50, size[0] / size[1], depth_range=(NEAR_M, 200_000.0))
        for ac in aircraft:
            self._add(ac)
        self.projector = Projector(aircraft, origin, size, self.view, self.tracks.keys)
        self.projector.tracks = self.tracks
        self._coverage: CoveragePass | None = None
        self._cockpit = None  # CockpitPass, made at the first cockpit picture
        self._outside = None  # ViewPass of the outside view when it is the small picture
        self._supersample = supersample
        from flight_replay.scene.layout import Layout

        self.layout = Layout()  # the outside view is the main picture
        self._main_view = None
        self.main_hidden: tuple[int, ...] = ()  # aircraft left out of the last main frame
        self.frame_size = tuple(size)  # the frame's (wider than size when split)
        self._pace = None  # the pace of the frame last submitted

    def set_layout(self, layout, frame_size: tuple[int, int] | None = None) -> None:
        """Make ``layout`` (``scene/layout.py``) the frame's: the cockpit view
        of ``layout.whose`` instead of the shot's camera, or (split) this
        renderer's picture as the left half of a frame of ``frame_size`` and
        that cockpit as the right half."""
        from flight_replay.scene.layout import main_view

        self.layout = layout
        self._main_view = main_view(layout, self.director, self.tracks, self.size)
        self._last_view = None
        if layout.split:
            self.frame_size = tuple(frame_size)

    def coverage(self) -> np.ndarray:
        """Which pixels the aircraft cover in the frame last rendered: (H, W)
        uint8 alpha, from a second pass of the aircraft alone (no sky, ground,
        haze, shadows or trails). Split, the frame's width with the outside
        view's on the left (the cockpit half has none)."""
        alpha = self._coverage_pass().render()
        if not self.layout.split:
            return alpha
        w, h = self.frame_size
        out = np.zeros((h, w), np.uint8)
        out[:, : alpha.shape[1]] = alpha
        return out

    def _coverage_pass(self) -> CoveragePass:
        if self._coverage is None:
            self._coverage = CoveragePass(self)
        return self._coverage

    def _add(self, ac: Aircraft) -> None:
        gfx = self._gfx
        group = gfx.Group()
        # All parts in one mesh: they share the material, and every object
        # drawn costs the same time on the CPU, however small. Parts that
        # turn (the model's joints) are a mesh each, turned every frame.
        material = gfx.MeshPhongMaterial(color=ac.color, shininess=20, specular="#333333")

        def mesh_of(part):
            return gfx.Mesh(
                gfx.Geometry(
                    positions=(part.positions - ac.model.origin).astype(np.float32),
                    indices=part.indices,
                    normals=part.normals,
                ),
                material,
            )

        fixed, turning = ac.model.split()
        still = gfx.Group()  # what the first shadow is made of
        if fixed is not None:
            mesh = mesh_of(fixed)
            group.add(mesh)
            still.add(gfx.Mesh(mesh.geometry, material))
        ac._mesh = group
        self.scene.add(group)
        ac._shadow = self.shadows.make(still) if still.children else None
        if ac._shadow is not None:
            self.scene.add(ac._shadow)
        for part, joint in zip(turning, ac.model.joints, strict=True):
            mesh = mesh_of(part)
            group.add(mesh)
            alone = gfx.Group()
            alone.add(gfx.Mesh(mesh.geometry, material))
            shadow = self.shadows.make(alone)
            if shadow is not None:
                self.scene.add(shadow)
            ac._moving.append((mesh, shadow, joint))
        if ac.trail_s > 0:
            fade = np.linspace(0.0, 1.0, TRAIL_POINTS, dtype=np.float32) ** 0.7
            colors = np.empty((TRAIL_POINTS, 4), np.float32)
            colors[:, :3] = np.array(gfx.Color(ac.color).to_physical(), np.float32)
            colors[:, 3] = fade
            ac._trail = gfx.Line(
                gfx.Geometry(positions=np.zeros((TRAIL_POINTS, 3), np.float32), colors=colors),
                gfx.LineMaterial(
                    thickness=ac.trail_width, color_mode="vertex", aa=True, alpha_mode="blend",
                    depth_write=False,
                ),
            )  # fmt: skip
            self.scene.add(ac._trail)

    def _update(self, t: float, pace: float | None = None) -> None:
        for ac in self.aircraft:
            ned, rot = ac.poses(np.array([t]), self.origin)
            visible = bool(np.isfinite(ned).all())
            ac._mesh.visible = visible
            matrix = None
            if visible:
                matrix = object_matrix(ned_to_world(ned[0]), rot[0], ac.model.to_body, ac.scale)
                ac._mesh.local.matrix = matrix
            self.shadows.place(ac._shadow, matrix)
            for mesh, shadow, joint in ac._moving:
                value = ac.flight.sample_many(np.array([t]), (joint.channel,))[joint.channel][0]
                turn = joint.matrix(joint.angle(value), ac.model.origin)
                mesh.local.matrix = turn
                self.shadows.place(shadow, None if matrix is None else matrix @ turn)
            if ac._trail is not None:
                times = np.linspace(t - ac.trail_s, t, TRAIL_POINTS)
                trail, _ = ac.poses(times, self.origin)
                buf = ac._trail.geometry.positions
                buf.data[:] = ned_to_world(trail)
                buf.update_full()
        self._aim(self.view(t if pace is None else pace))
        for update in self.updaters:
            update(t)

    def view(self, pace: float) -> View:
        """Where the camera is for the frame at ``pace`` (``scene/tempo.py``;
        the flight time when the scene has no tempo or holds), with the field
        of view the library can draw (``screen.drawn``). The last one is kept:
        a frame's render and its overlay ask for the same."""
        last = self._last_view
        if last is not None and last[0] == pace:
            return last[1]
        if self._main_view is not None:
            v = self._main_view(pace)
        else:
            v = camera_view(self.director, pace, self.tracks, self.size)
        self._last_view = (pace, v)
        return v

    def _aim(self, view: View) -> None:
        point_camera(self.camera, view, self.size[0] / self.size[1])
        self.environment.place(ned_to_world(view.eye))

    def cockpit(self, i: int, pace: float, size: tuple[int, int], hfov_deg: float,
                cone: bool = True):  # fmt: skip
        """Aircraft ``i``'s cockpit picture (``scene/cockpit.py``) of ``size``
        for the frame at ``pace``, made after that frame's ``render`` or
        ``submit``: a ``CockpitPicture``, or None where it has no position."""
        from flight_replay.scene.cockpit import CockpitPass

        size = (int(size[0]), int(size[1]))
        if self._cockpit is None or self._cockpit.size != size:
            self._cockpit = CockpitPass(self, size, self._supersample)
        t = float(self.director.tempo.flight(pace))
        return self._cockpit.render(i, t, hfov_deg, cone)

    def outside(self, pace: float, size: tuple[int, int]):
        """The shot's camera as a small picture of ``size`` (the outside view
        when the cockpit is the main picture), made after the frame at
        ``pace``: an ``OutsidePicture`` (the image and its view)."""
        from flight_replay.scene.cockpit import ViewPass
        from flight_replay.scene.layout import outside_tracks, outside_view
        from flight_replay.scene.overlay.inset import OutsidePicture

        size = (int(size[0]), int(size[1]))
        if self._outside is None or self._outside[0].size != size:
            self._outside = (ViewPass(self, size, self._supersample),
                             outside_tracks(self.tracks, size))  # fmt: skip
        vp, tracks = self._outside
        view = outside_view(self.director, pace, tracks, size)
        return OutsidePicture(vp.picture(view), view)

    def _hidden_objects(self, pace: float) -> list:
        """What the main picture leaves out at ``pace`` (the layout's)."""
        out = []
        for i in self.layout.hidden(pace):
            ac = self.aircraft[i]
            out += [ac._mesh, ac._shadow, ac._trail, *(shadow for _, shadow, _ in ac._moving)]
            if not self.layout.cone and i < len(self.cones):
                out.append(self.cones[i].group)
        return [o for o in out if o is not None]

    def render(self, pace: float, out: np.ndarray | None = None) -> np.ndarray:
        """The frame at ``pace`` (seconds), (H, W, 4) uint8 RGBA, written into
        ``out`` when given. Frames are addressed by pace (``scene/tempo.py``),
        which is the flight time unless the scene has slow motion or holds."""
        self.submit(pace)
        return self.collect(out)

    def submit(self, pace: float, coverage: bool = False) -> None:
        """Start the frame at ``pace`` on the GPU (with ``coverage``, its
        coverage pass too) and return without waiting; ``collect`` gives it.
        The caller can work meanwhile, as long as it changes nothing here."""
        self._update(float(self.director.tempo.flight(pace)), pace)
        self._pace = pace
        self.main_hidden = self.layout.hidden(pace)  # the coverage pass leaves them out too
        hidden = self._hidden_objects(pace)
        shown = [o.visible for o in hidden]
        try:
            for o in hidden:
                o.visible = False
            self._renderer.render(self.scene, self.camera)
            self._target.request()
            if coverage:
                self._coverage_pass().submit()
        finally:
            for o, v in zip(hidden, shown, strict=True):
                o.visible = v

    def collect(self, out: np.ndarray | None = None) -> np.ndarray:
        """The frame last submitted, as ``render`` gives it: (split) this
        renderer's picture on the left and the cockpit on the right."""
        if not self.layout.split:
            return self._target.read(out)
        w, h = self.frame_size
        if out is None:
            out = np.empty((h, w, 4), np.uint8)
        pw = self.size[0]
        self._target.read(out[:, :pw])
        lay = self.layout
        pic = self.cockpit(lay.whose, self._pace, (w - pw, h), lay.fov, lay.cone)
        if pic is None:  # no data: the sky's colour
            out[:, pw:] = out[:1, pw - 1 : pw]
        else:
            out[:, pw:] = pic.image
        return out
