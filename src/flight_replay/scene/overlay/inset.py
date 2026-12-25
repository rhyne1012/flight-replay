"""Cockpit pictures over the strip's panels (``[overlay.inset]``).

Each aircraft of the pair may have a small picture above its panel of the
strip, as wide as the panel: the view from its cockpit
(``scene/cockpit.py``), with a few symbols of the onboard video's HUD over
it, drawn by the HUD's own elements with the picture's camera. The centre
of the picture is the aircraft's nose axis, where the HUD's nose symbol
sits. A tab in the aircraft's colour in the top corner on its side names
it, as the panel under it does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skia

from flight_replay.hud.draw import Pen, Rect, Shadow
from flight_replay.hud.style import REFERENCE_HEIGHT, RGBA
from flight_replay.hud.typeset import Face
from flight_replay.scene.overlay.look import InsetLook
from flight_replay.scene.overlay.state import WHITE

FULL = [0.0, 0.0, 1.0, 1.0]
OUTSIDE_TAB = "3D"  # the tab of the outside view's small picture
NAME_SHADOW = (0, 0, 0, 200)  # under a callsign written on the picture
LOS_LINE = 1.5  # width of the line of sight over it, ref px
NOSE_BOX = [0.4, 0.4, 0.6, 0.6]


HUD_CHANNELS = ("airspeed.ias", "alt.amsl", "heading")  # what the "hud" set reads besides attitude


def symbol_elements(symbols: str) -> list[dict]:
    """The HUD elements (layout tables) of ``[overlay.inset] symbols`` and
    ``main_symbols``. "hud" is the onboard video's HUD, trimmed: attitude,
    heading, speed and height tapes, no readouts (the strip has them) and
    no commands; its boxes keep off the title, the clock and the small
    pictures."""
    if symbols == "none":
        return []
    if symbols == "hud":
        return [
            {"type": "pitch_ladder", "box": [0.21, 0.22, 0.79, 0.80]},
            {"type": "flight_path_marker", "box": [0.21, 0.22, 0.79, 0.80]},
            {"type": "aircraft_reference", "box": [0.43, 0.43, 0.57, 0.57]},
            {"type": "roll_scale", "box": [0.30, 0.22, 0.70, 0.50]},
            {"type": "heading_tape", "box": [0.36, 0.14, 0.64, 0.20], "track": True},
            {"type": "speed_tape", "box": [0.085, 0.24, 0.15, 0.60], "command": None,
             "trend": 0.0, "secondary": None, "label": "SPD"},
            {"type": "altitude_tape", "box": [0.85, 0.24, 0.915, 0.60], "command": None,
             "label": "HGT"},
        ]  # fmt: skip
    if symbols == "full":
        ladder = [
            {"type": "pitch_ladder", "box": FULL, "step": 10.0, "label_every": 10.0},
            {"type": "roll_scale", "box": FULL, "radius": 200.0, "show_value": False},
        ]
    elif symbols == "lean":
        ladder = [{"type": "pitch_ladder", "box": FULL, "step": 10.0, "label_every": 20.0,
                   "bar_half_width": 70.0, "gap": 28.0, "short_half_width": 18.0}]  # fmt: skip
    else:  # minimal: the horizon alone (no bar is near enough the centre)
        ladder = [{"type": "pitch_ladder", "box": FULL, "radius": 1.0}]
    return [*ladder, {"type": "flight_path_marker", "box": FULL},
            {"type": "aircraft_reference", "box": NOSE_BOX}]  # fmt: skip


def corner_panels(safe: Rect, width: float, gap: float) -> tuple[Rect, Rect]:
    """Panels of no height under the safe area's bottom corners, so that a
    picture ``width`` wide above each ends at the safe area's bottom edge."""
    x0, _, x1, y1 = safe
    return (x0, y1 + gap, x0 + width, y1 + gap), (x1 - width, y1 + gap, x1, y1 + gap)


def viewfinder(pen: Pen, rect: Rect, width: float, seen=(), colors=None) -> None:
    """A camera's marks over a picture: a bracket in each corner, a cross
    with an open middle at the centre, and a box round each aircraft in view
    (``seen``: CockpitPicture.seen), in its colour."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    inset, arm, gap = 0.09 * h, 0.11 * h, 0.035 * h
    for cx, sx in ((x0 + inset, 1.0), (x1 - inset, -1.0)):
        for cy, sy in ((y0 + inset, 1.0), (y1 - inset, -1.0)):
            pen.polyline([(cx + sx * arm, cy), (cx, cy), (cx, cy + sy * arm)], width=width)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        far = gap + arm
        pen.line((mx + dx * gap, my + dy * gap), (mx + dx * far, my + dy * far), width=width)
    for j, x, y, half in seen:
        half = max(half * w * 1.25, 0.05 * h)  # a little room round it; never smaller than a mark
        bx, by = x0 + x * w, y0 + y * h
        if not (x0 + half < bx < x1 - half and y0 + half < by < y1 - half):
            continue  # not wholly in the picture
        color = None if colors is None else colors.get(j)
        corners = [
            (bx - half, by - half),
            (bx + half, by - half),
            (bx + half, by + half),
            (bx - half, by + half),
        ]
        pen.polyline(corners, color, width, closed=True)


@dataclass(frozen=True)
class OutsidePicture:
    """The outside view as a small picture (the outside view, with the
    cockpit as the main picture), and the view it was seen from."""

    image: np.ndarray  # (H, W, 4) uint8 RGBA
    view: object  # camera.View


class Symbols:
    """HUD symbols (``symbol_elements``) over a cockpit picture of any size,
    drawn by the HUD's own elements with the picture's camera. ``scale``:
    the symbols' size, as a share of the HUD's on a frame as high."""

    def __init__(self, symbols: str, fov: float, scale: float = 1.0,
                 units: str = "aviation", speed_unit: str | None = None) -> None:  # fmt: skip
        """``units``: the tapes' unit set, aviation or metric; ``speed_unit``:
        the speed tape's own unit over it (kt, km/h or m/s; None: the set's)."""
        self.symbols = symbols
        self.fov = fov
        self.scale = scale
        self.units = units
        self.speed_unit = speed_unit
        self._hud = None

    def _for(self, w: int, h: int, u: float, hfov: float | None = None):
        hfov = self.fov if hfov is None else hfov
        key = (w, h, u, hfov)
        if self._hud is None or self._hud[0] != key:
            from flight_replay.hud.layout import Layout
            from flight_replay.hud.renderer import Hud
            from flight_replay.hud.style import Style

            elements = symbol_elements(self.symbols)
            if self.speed_unit is not None:
                for e in elements:
                    if e["type"] == "speed_tape":
                        e["unit"] = self.speed_unit
            layout = Layout.model_validate({"camera": {"hfov": hfov}, "units": self.units,
                                            "element": elements})  # fmt: skip
            hud = Hud(layout, w, h)
            hud.style = Style.resolve(layout.style, round(REFERENCE_HEIGHT * self.scale * u))
            self._hud = (key, hud)
        return self._hud[1]

    def draw(self, canvas, size: tuple[int, int], u: float, rotation: np.ndarray,
             velocity: np.ndarray, values: dict | None = None,
             hfov: float | None = None) -> None:  # fmt: skip
        """Draw over ``canvas`` (a picture of ``size`` px, the frame ``u``
        times 1080 lines high) for an aircraft with body-to-NED ``rotation``
        and NED ``velocity``; ``values``: more channels by the HUD's names
        (``HUD_CHANNELS``, SI units, heading in radians), where the tapes
        read them; ``hfov``: the picture's own field of view (a mounted
        camera's), where it is not the overlay's."""
        if self.symbols == "none":
            return
        from flight_replay.hud.projection import dcm_to_quat
        from flight_replay.timeline import FlightState

        r, v = rotation, velocity
        state = FlightState(0.0, {
            "attitude.q": dcm_to_quat(r), "vel.n": float(v[0]), "vel.e": float(v[1]),
            "vel.d": float(v[2]), "roll": float(np.arctan2(r[2, 1], r[2, 2])),
            **{k: float(x) for k, x in (values or {}).items() if np.isfinite(x)},
        }, {})  # fmt: skip
        self._for(int(size[0]), int(size[1]), u, hfov).draw(canvas, state)


class CockpitInsets:
    """Where the pictures go and how they are drawn. ``panels`` are the
    strip's left and right panel boxes (ref px), ``pair`` the aircraft in
    them; ``aircraft`` is ``[overlay.inset] aircraft``. Each picture sits
    above its panel, as wide as it is: for pictures in the bottom corners
    (``corner_panels``) the panels are lines along the safe area's bottom."""

    def __init__(self, look: InsetLook, panels: tuple[Rect, Rect], pair: tuple[int, int],
                 aircraft: str, symbols: str, fov: float, frame: str,
                 name: str = "tab") -> None:  # fmt: skip
        self.look = look
        self.name = name  # "tab": the callsign on a tab of the colour; "text": in white on a shadow
        self.symbols = symbols
        self.fov = fov
        self.frame = frame
        self.drawer = Symbols(symbols, fov, look.symbols)
        self.tab = Face(look.tab_font, look.tab_cap)
        keep = {"both": (0, 1), "first": (0,), "second": (1,)}[aircraft]
        self.boxes: list[tuple[int, Rect, bool]] = []  # (aircraft, ref px box, on the left)
        for k in keep:
            if k >= len(pair):
                continue  # a scene of one aircraft has no second
            x0, y0, x1, _ = panels[k]
            h = (x1 - x0) / look.aspect
            self.boxes.append((pair[k], (x0, y0 - look.gap - h, x1, y0 - look.gap), k == 0))
        self._hud = None

    @property
    def aircraft(self) -> list[int]:
        return [i for i, _, _ in self.boxes]

    def size(self, u: float) -> tuple[int, int]:
        """A picture's size in frame px (the frame ``u`` times 1080 lines high)."""
        _, (x0, y0, x1, y1), _ = self.boxes[0]
        return round((x1 - x0) * u), round((y1 - y0) * u)

    def draw(self, pen: Pen, u: float, pictures: dict, names: dict[int, str],
             colors: dict[int, RGBA], positions: np.ndarray | None = None) -> None:  # fmt: skip
        """Draw each aircraft's picture (``pictures``: index -> CockpitPicture,
        or OutsidePicture where the outside view takes that place; over it
        the line of sight between ``positions``, the pair's NED positions)."""
        lk = self.look
        glass = lk.glass
        radius = glass.radius * u if glass is not None else 0.0
        for i, box, left in self.boxes:
            pic = pictures.get(i)
            if pic is None:
                continue
            x0, y0, x1, y1 = rect = tuple(v * u for v in box)
            pen.picture(rect, pic.image, radius)
            outside = isinstance(pic, OutsidePicture)
            if not outside and pic.symbols == "viewfinder":
                viewfinder(pen, rect, lk.line * u, pic.seen, colors)
            elif not outside and pic.symbols == "hud" and self.symbols != "none":
                with pen.window(rect, radius) as canvas:
                    self.drawer.draw(canvas, self.size(u), u, pic.rotation, pic.velocity,
                                     hfov=pic.hfov)  # fmt: skip
            if outside and positions is not None and np.isfinite(positions).all():
                xy, z = pic.view.project(positions, (x1 - x0) / (y1 - y0))
                if (z > 0).all():
                    px = [(x0 + (x + 1) / 2 * (x1 - x0), y0 + (1 - y) / 2 * (y1 - y0))
                          for x, y in xy]  # fmt: skip
                    with pen.clip(rect):
                        pen.line(px[0], px[1], WHITE, LOS_LINE * u, None, outline=0.6 * u,
                                 cap="round")  # fmt: skip
                        pen.flush()
            color = colors[i]
            if self.frame == "glass" and glass is not None:
                pen.rim(rect, glass, u)
            else:
                path = skia.Path()
                w = lk.line * u
                inner = skia.Rect.MakeLTRB(x0 + w / 2, y0 + w / 2, x1 - w / 2, y1 - w / 2)
                rr = max(0.0, radius - w / 2)
                path.addRRect(skia.RRect.MakeRectXY(inner, rr, rr))
                pen.path(path, color, w, outline=0.0)
            face = self.tab.with_cap(lk.tab_cap * u)
            name = OUTSIDE_TAB if outside else names[i]
            tw = max(face.width(name) + 2 * lk.tab_pad * u, lk.tab_height * u)
            th = lk.tab_height * u
            tx = x0 if left else x1 - tw
            if self.name == "none" and not outside:
                pass
            elif self.name in ("text", "none"):
                big = face.with_cap(lk.name_cap * u)
                pad = lk.name_pad * u
                pen.write(x0 + pad if left else x1 - pad, y0 + pad + big.cap, name, big, WHITE,
                          "left" if left else "right", outline=0.0,
                          shadow=Shadow(NAME_SHADOW, 3.0 * u))  # fmt: skip
            else:
                pen.tab((tx, y0, tx + tw, y0 + th), color, rect, glass, u)
                pen.write(tx + tw / 2, y0 + th / 2 + face.cap / 2, name, face, WHITE, "center",
                          outline=0.0)  # fmt: skip
            pen.flush()
