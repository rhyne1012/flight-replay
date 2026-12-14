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

from dataclasses import dataclass

import numpy as np

from flight_replay.scene.camera import Tracks, View
from flight_replay.scene.cockpit import VELOCITY_DT_S, cockpit_view
from flight_replay.scene.screen import camera_view


@dataclass(frozen=True)
class Layout:
    """``main``: "scene" (the outside view, as before) or "cockpit";
    ``whose``: index of the aircraft whose cockpit is the main picture
    (None with ``main`` "scene"); ``fov``: its horizontal field of view."""

    main: str = "scene"
    whose: int | None = None
    fov: float = 80.0
    cone: bool = True  # its own scoring cone stays (a ring round the nose)

    @property
    def cockpit(self) -> bool:
        return self.main == "cockpit" and self.whose is not None

    @property
    def split(self) -> bool:
        return self.main == "split" and self.whose is not None

    def picture_size(self, size: tuple[int, int]) -> tuple[int, int]:
        """The outside view's size in a frame of ``size``: the left half
        when split, else the whole frame."""
        return (size[0] // 2, size[1]) if self.split else size

    def hidden(self, pace: float) -> tuple[int, ...]:
        """Aircraft left out of the main picture at ``pace``: the one whose
        cockpit it is (its own model would fill the view)."""
        return (self.whose,) if self.cockpit else ()


def layout_of(inset, pair: tuple[int, int] | None) -> Layout:
    """The layout of ``[overlay.inset]`` options for the duel ``pair``
    (aircraft indices); the outside view when there is no duel or no inset."""
    if inset is None or not inset.show or pair is None:
        return Layout()
    whose = pair[0 if inset.whose == "first" else 1]
    if inset.split:
        return Layout("split", whose, inset.fov, inset.cone)
    if inset.main == "scene":
        return Layout()
    return Layout("cockpit", whose, inset.fov, inset.cone)


def pose_at(tracks: Tracks, i: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aircraft ``i``'s position (NED), body-to-NED rotation and velocity
    (NED, m/s, from positions) at flight time ``t``; NaN without data."""
    s = tracks.subjects[i]
    dt = VELOCITY_DT_S
    ned, rot = s.pose(np.array([t - dt, t, t + dt]))
    velocity = (ned[2] - ned[0]) / (2 * dt)
    return ned[1], rot[1], velocity


def main_view(layout: Layout, director, tracks: Tracks, size: tuple[int, int]):
    """A function from pace to the main picture's ``View``."""
    if not layout.cockpit:
        return lambda pace: camera_view(director, pace, tracks, size)
    aspect = size[0] / size[1]
    held: list[View] = []

    def view(pace: float) -> View:
        t = float(director.tempo.flight(pace))
        ned, rot, _ = pose_at(tracks, layout.whose, t)
        if not (np.isfinite(ned).all() and np.isfinite(rot).all()):
            # no data: the last cockpit view, or the shot's camera before any
            return held[-1] if held else camera_view(director, pace, tracks, size)
        v = cockpit_view(ned, rot, layout.fov, aspect)
        held[:] = [v]
        return v

    return view


def outside_tracks(tracks: Tracks, size: tuple[int, int]) -> Tracks:
    """The same aircraft framed for a picture of ``size``, without keep-out."""
    return Tracks(tracks.subjects, size[0] / size[1], tracks.default)


def outside_view(director, pace: float, tracks: Tracks, size: tuple[int, int]) -> View:
    """The shot's camera for a small picture of ``size`` (``outside_tracks``)."""
    return camera_view(director, pace, tracks, size)
