"""Which picture is the main one: the outside 3D view (the shot's camera) or
an aircraft's cockpit view (``[overlay.inset] main``).

The renderer, the GPU-free projector and the overlay all take the main
view here, so that a plan made without a GPU is the plan the renderer
draws. With the cockpit as the main picture, the outside view is shown
small over that aircraft's panel (a tactical view, ``outside_view``),
framed for the small picture's shape without the keep-out of the cockpit
pictures.
"""

from __future__ import annotations

import bisect
import dataclasses
from dataclasses import dataclass, field

import numpy as np

from flight_replay.scene.camera import Tracks, View
from flight_replay.scene.cockpit import VELOCITY_DT_S, cockpit_view
from flight_replay.scene.screen import camera_view


@dataclass(frozen=True)
class Layout:
    """``main``: "scene" (the outside view, as before), "cockpit" or
    "split"; ``whose``: index of the aircraft whose cockpit is shown large
    (None: never); ``fov``: its horizontal field of view; ``starts`` and
    ``mains``: each shot's start (flight time) and its own ``main`` (None:
    the scene's), so that a shot may swap the pictures; ``tempo``: the
    clip's time map, from pace to flight time. A camera mounted on that
    aircraft's model (``model.Mount``, ``with_mount``): ``eye``, its place
    in body axes (forward, right, down; metres from the aircraft's
    position), ``turn``, its axes to body axes (None: along the nose),
    ``symbols`` (hud, viewfinder or none) and ``own_model`` (the aircraft's
    own model stays in its picture)."""

    main: str = "scene"
    whose: int | None = None
    fov: float = 80.0
    cone: bool = True  # its own scoring cone stays (a ring round the nose)
    starts: tuple[float, ...] = ()
    mains: tuple[str | None, ...] = ()
    tempo: object = field(default=None, compare=False)
    eye: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn: tuple | None = None  # three rows of three
    symbols: str = "hud"
    own_model: bool = False

    @property
    def split(self) -> bool:
        return self.main == "split" and self.whose is not None

    @property
    def any_cockpit(self) -> bool:
        """Whether the cockpit is ever the large picture (not split)."""
        if self.whose is None or self.main == "split":
            return False
        return self.main == "cockpit" or "cockpit" in self.mains

    def cockpit_at(self, pace: float) -> bool:
        """Whether the cockpit fills the frame at ``pace``."""
        if not self.any_cockpit:
            return False
        if not self.starts:
            return self.main == "cockpit"
        t = float(self.tempo.flight(pace)) if self.tempo is not None else pace
        i = max(0, bisect.bisect_right(self.starts, t) - 1)
        own = self.mains[i] if i < len(self.mains) else None
        return (own or self.main) == "cockpit"

    def picture_size(self, size: tuple[int, int]) -> tuple[int, int]:
        """The outside view's size in a frame of ``size``: the left half
        when split, else the whole frame."""
        return (size[0] // 2, size[1]) if self.split else size

    def hidden(self, pace: float) -> tuple[int, ...]:
        """Aircraft left out of the main picture at ``pace``: the one whose
        cockpit it is (its own model would fill the view)."""
        return (self.whose,) if self.cockpit_at(pace) and not self.own_model else ()

    def with_mount(self, model, scale: float = 1.0) -> Layout:
        """This layout with the large cockpit picture taken from ``model``'s
        mounted camera (the model of the aircraft ``whose``, drawn ``scale``
        times life size); itself where the model has none."""
        mount = model.mount
        if mount is None or self.whose is None:
            return self
        return dataclasses.replace(
            self, fov=self.fov if mount.fov is None else mount.fov,
            eye=tuple(float(x) for x in model.eye(scale)),
            turn=tuple(tuple(float(x) for x in row) for row in mount.rotation()),
            symbols=mount.symbols, own_model=mount.own_model,
        )  # fmt: skip

    def camera(self, ned: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The large cockpit picture's camera for an aircraft at ``ned``
        with body-to-NED rotation ``rot``: its position (NED) and its own
        rotation to NED (forward, right, down)."""
        eye = np.asarray(ned, dtype=np.float64) + rot @ np.array(self.eye)
        return eye, rot if self.turn is None else rot @ np.array(self.turn)


def layout_of(inset, pair: tuple[int, int] | None, starts=(), mains=(), tempo=None) -> Layout:
    """The layout of ``[overlay.inset]`` options for the duel ``pair``
    (aircraft indices) and the shots' own ``main`` (``starts``, ``mains``);
    the outside view when there is no duel or no inset."""
    if inset is None or not inset.show or pair is None:
        return Layout()
    whose = pair[0 if inset.whose == "first" else 1]
    main = "split" if inset.split else inset.main
    return Layout(main, whose, inset.fov, inset.cone, tuple(starts), tuple(mains), tempo)


def pose_at(tracks: Tracks, i: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aircraft ``i``'s position (NED), body-to-NED rotation and velocity
    (NED, m/s, from positions) at flight time ``t``, held at its first or
    last sample outside its data, so that the cockpit view depends on the
    time alone; NaN in a gap of the data. At the ends of the data the
    velocity is one-sided (zero for an aircraft with a single sample)."""
    s = tracks.subjects[i]
    t = float(np.clip(t, *s.span))
    dt = VELOCITY_DT_S
    times = np.clip(np.array([t - dt, t, t + dt]), *s.span)
    ned, rot = s.pose(times)
    velocity = np.zeros(3)
    if times[2] > times[0] and np.isfinite(ned[[0, 2]]).all():
        velocity = (ned[2] - ned[0]) / (times[2] - times[0])
    return ned[1], rot[1], velocity


def main_view(layout: Layout, director, tracks: Tracks, size: tuple[int, int]):
    """A function from pace to the main picture's ``View``."""
    if not layout.any_cockpit:
        return lambda pace: camera_view(director, pace, tracks, size)
    aspect = size[0] / size[1]

    def view(pace: float) -> View:
        if not layout.cockpit_at(pace):
            return camera_view(director, pace, tracks, size)
        t = float(director.tempo.flight(pace))
        ned, rot, _ = pose_at(tracks, layout.whose, t)  # held at the ends of its data
        if not (np.isfinite(ned).all() and np.isfinite(rot).all()):
            return camera_view(director, pace, tracks, size)  # a gap in its data
        return cockpit_view(*layout.camera(ned, rot), layout.fov, aspect)

    return view


def outside_tracks(tracks: Tracks, size: tuple[int, int]) -> Tracks:
    """The same aircraft framed for a picture of ``size``, without keep-out."""
    return Tracks(tracks.subjects, size[0] / size[1], tracks.default)


def outside_view(director, pace: float, tracks: Tracks, size: tuple[int, int]) -> View:
    """The shot's camera for a small picture of ``size`` (``outside_tracks``)."""
    return camera_view(director, pace, tracks, size)
