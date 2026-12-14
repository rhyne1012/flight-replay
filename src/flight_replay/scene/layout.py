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
    clip's time map, from pace to flight time."""

    main: str = "scene"
    whose: int | None = None
    fov: float = 80.0
    cone: bool = True  # its own scoring cone stays (a ring round the nose)
    starts: tuple[float, ...] = ()
    mains: tuple[str | None, ...] = ()
    tempo: object = field(default=None, compare=False)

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
        return (self.whose,) if self.cockpit_at(pace) else ()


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
    velocity is one-sided."""
    s = tracks.subjects[i]
    t = float(np.clip(t, *s.span))
    dt = VELOCITY_DT_S
    ned, rot = s.pose(np.array([t - dt, t, t + dt]))
    ok = np.isfinite(ned).all(axis=1)
    if ok[0] and ok[2]:
        velocity = (ned[2] - ned[0]) / (2 * dt)
    elif ok[1] and (ok[0] or ok[2]):
        velocity = (ned[2] - ned[1]) / dt if ok[2] else (ned[1] - ned[0]) / dt
    else:
        velocity = np.full(3, np.nan)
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
        return cockpit_view(ned, rot, layout.fov, aspect)

    return view


def outside_tracks(tracks: Tracks, size: tuple[int, int]) -> Tracks:
    """The same aircraft framed for a picture of ``size``, without keep-out."""
    return Tracks(tracks.subjects, size[0] / size[1], tracks.default)


def outside_view(director, pace: float, tracks: Tracks, size: tuple[int, int]) -> View:
    """The shot's camera for a small picture of ``size`` (``outside_tracks``)."""
    return camera_view(director, pace, tracks, size)
