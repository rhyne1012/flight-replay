"""The looks of the overlay's elements: one set of sizes and colours per variant.

Sizes are reference pixels (a frame 1080 lines high) and text sizes are cap
heights. Three directions were studied as still frames:

- **B, "ATC data block"** (the chosen one): small flat plates, near-black at
  50 %, square corners, no border; B612; the identity colour as a bar on the
  leader side; history dots for the trail.
- **A, "HUD family"**: no plates, the HUD's dark outline on every mark,
  B612 Bold in capitals; an identity tick before the callsign; a fading
  outlined trail.
- **C, "broadcast telemetry"**: mixed case Barlow on a soft dark shadow, no
  plate; callsign chips at the aircraft and a head-to-head strip; a
  tapering ribbon for the trail. Its title (and the clock made to match it)
  was chosen over B's plate title.

Each element's ``style`` option picks one of these by name.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from flight_replay.hud.draw import Glass, Shadow

RGBA = tuple[int, int, int, int]

# The words written beside the scoring readouts.
SCORE_WORD = "SCORE"  # an aircraft's own scoring time
OPP_WORD = "OPP"  # the opponent's scoring time against it
ANGLE_WORD = "ANGLE"  # the angle between its nose and the line to the opponent

PLATE: RGBA = (11, 15, 20, 128)  # #0B0F14 at 50 %: white text over it keeps >= 5.9:1
# Frosted glass for the plates (chosen from sample frames on 2026-12-14): what is
# under a plate blurred, tinted darker than the flat plate, rounded, with a rim;
# [overlay] plate = "flat" keeps the flat plates.
GLASS = Glass()
# Clear glass ([overlay] plate = "clear", 2026-12-15): lighter, as the
# frosted materials of phone interfaces are: less tint, more blur, colour
# under it a little richer; text on it gets a soft shadow instead.
CLEAR_GLASS = Glass(tint=(11, 15, 20, 77), blur=20.0, sheen=0.16, rim_top=0.50, rim_bottom=0.14,
                    saturation=1.5)  # fmt: skip
CLEAR_TEXT_SHADOW = Shadow((0, 0, 0, 170), 3.0)
DIM: RGBA = (205, 212, 220, 255)  # units and secondary text on a plate: white at about 85 %
SUBTITLE: RGBA = (225, 230, 236, 255)
OUTLINE: RGBA = (0, 0, 0, 200)
# Under a tag's text where it has no plate ([overlay.label] backing = "shadow"):
# heavier than the title's, as the text is over the ground as often as the sky.
TAG_SHADOW = Shadow((0, 0, 0, 200), 5.0)
SHADOW = Shadow((0, 0, 0, 150), 2.5)  # 60 % black: 35 % (the first guess) fails over haze
SAFE_GAP = 16.0  # between the title or clock and a label, ref px


@dataclass(frozen=True)
class BlockLook:
    """A data block: head row (callsign, role), rows of readouts, a state row."""

    plate: RGBA | None
    value_font: str
    small_font: str
    head_font: str
    role_font: str
    value_cap: float
    small_cap: float
    head_cap: float
    role_cap: float
    value_outline: float  # 0: none (on a plate)
    small_outline: float
    edge: RGBA
    bar: float  # identity bar on the leader side, width (0: none)
    tick: tuple[float, float] | None  # identity tick before the callsign (w, h)
    pad_x: float
    pad_y: float
    row_pitch: float  # baseline to baseline
    head_pitch: float  # head baseline to the first row's baseline
    unit_gap: float
    col_gap: float
    dim: RGBA
    leader: float
    leader_outline: float
    caps: bool  # role in capitals
    rule: float = 4.0  # height of the SCORE progress rule
    opp_rule: float = 2.0  # height of the OPP progress rule (secondary)
    rule_gap: float = 14.0  # baseline of the state row to its rules
    glass: Glass | None = GLASS  # frosted plate, where there is a plate; None: the flat plate


BLOCK = BlockLook(
    plate=PLATE, value_font="B612-Regular.ttf", small_font="B612-Regular.ttf",
    head_font="B612-Bold.ttf", role_font="B612-Regular.ttf", value_cap=34.0, small_cap=24.0,
    head_cap=30.0, role_cap=20.0, value_outline=0.0, small_outline=0.0, edge=OUTLINE, bar=6.0,
    tick=None, pad_x=16.0, pad_y=14.0, row_pitch=51.0, head_pitch=51.0, unit_gap=8.0,
    col_gap=26.0, dim=DIM, leader=2.2, leader_outline=1.6, caps=True,
)  # fmt: skip

OUTLINED = BlockLook(
    plate=None, value_font="B612-Bold.ttf", small_font="B612-Bold.ttf",
    head_font="B612-Bold.ttf", role_font="B612-Bold.ttf", value_cap=36.0, small_cap=24.0,
    head_cap=24.0, role_cap=20.0, value_outline=3.2, small_outline=2.4, edge=(0, 0, 0, 215),
    bar=0.0, tick=(5.0, 24.0), pad_x=10.0, pad_y=10.0, row_pitch=54.0, head_pitch=54.0,
    unit_gap=9.0, col_gap=30.0, dim=(255, 255, 255, 255), leader=2.0, leader_outline=1.6,
    caps=True,
)  # fmt: skip

BLOCK_LOOKS = {"block": BLOCK, "outline": OUTLINED}


@dataclass(frozen=True)
class TagLook:
    """The tag (chosen from sample frames on 2026-12-13): the callsign in a tab
    of the aircraft's colour on the leader side, then only the aircraft's own
    scoring time (SCORE) in bold with a thin rule to the winning time. Being
    scored on is read from the opponent's tag and the marker square, so
    nothing is said twice; the values are in the bottom strip."""

    plate: RGBA = PLATE
    glass: Glass | None = GLASS  # frosted plate; None: the flat plate
    tab_font: str = "B612-Bold.ttf"
    tab_cap: float = 30.0
    tab_pad: float = 11.0  # each side of the callsign in its tab
    name_font: str = "B612-Bold.ttf"  # "SCORE" and "s"
    name_cap: float = 20.0
    value_font: str = "B612-Bold.ttf"
    value_cap: float = 34.0
    pad_x: float = 14.0
    pad_top: float = 14.0
    pad_bottom: float = 15.0
    gap: float = 8.0  # between SCORE, its value and "s"
    win_gap: float = 11.0  # between WIN and the time after it
    rule: float = 2.5
    rule_gap: float = 11.0  # value baseline to the rule
    track: RGBA = (255, 255, 255, 45)  # the rule's empty part
    named: RGBA = (255, 255, 255, 200)  # SCORE and s above zero, not scoring
    quiet: RGBA = (255, 255, 255, 75)  # SCORE at zero: there, but quiet
    leader: float = 2.2
    leader_outline: float = 1.6
    bare_tab: float = 18.0  # width of a tab without the callsign ([overlay.label] callsign)
    shadow: Shadow | None = None  # under the text where there is no plate
    color_leader: float = 3.4  # the leader in the aircraft's colour ([overlay.label] identity)
    name_gap: float = 12.0  # between a callsign written without a tab and SCORE
    stain: float = 70.0  # identity = "stain": how far the colour reaches along the capsule
    stain_alpha: int = 170  # and its strength where it is full (0 to 255), as the strip's bar


TAG = TagLook()
# The tag without a plate (chosen from sample frames on 2026-12-24): its text on
# a soft shadow, a little stronger where the plate's darkness helped before.
BARE_TAG = dataclasses.replace(TAG, shadow=TAG_SHADOW, named=(255, 255, 255, 235),
                               quiet=(255, 255, 255, 120), track=(255, 255, 255, 70))  # fmt: skip


def tint(color: RGBA, k: float = 0.45) -> RGBA:
    """``color`` mixed with white: an aircraft's colour light enough to read
    as text or as a thin line (a dark blue becomes a lighter blue)."""
    r, g, b = (round(v + (255 - v) * k) for v in color[:3])
    return (r, g, b, 255)


def scaled_look(look, k: float):
    """``look`` (a dataclass of sizes and colours) with every size times ``k``:
    the float fields and the tick; colours, fonts, glass and the leader
    lengths a style tries stay as they are."""
    if k == 1.0:
        return look
    over = {}
    for f in dataclasses.fields(look):
        v = getattr(look, f.name)
        if isinstance(v, float):
            over[f.name] = v * k
        elif f.name == "tick" and v is not None:
            over[f.name] = tuple(x * k for x in v)
    return dataclasses.replace(look, **over)


@dataclass(frozen=True)
class StripLook:
    """The head-to-head strip: a panel per aircraft (identity tab on the outer
    side, values in a row, each with its value in the other system small
    under it) and range and closing speed between them, on plates level with the
    bottom of the safe area. Smaller than the tags: it is read, not watched."""

    plate: RGBA = PLATE
    glass: Glass | None = GLASS  # frosted plate; None: the flat plate
    height: float = 60.0
    tab_w: float = 36.0  # at least: wider for a longer callsign
    tab_pad: float = 9.0  # each side of the callsign in its tab
    tab_font: str = "B612-Bold.ttf"
    tab_cap: float = 24.0
    value_font: str = "B612-Regular.ttf"
    value_cap: float = 21.6
    unit_font: str = "B612-Regular.ttf"
    unit_cap: float = 13.0
    second_cap: float = 15.0
    pad_x: float = 10.0
    value_top: float = 30.0  # plate top to the values' baseline
    second_drop: float = 20.5  # value baseline to the second value's baseline
    cell_gap: float = 21.6  # between the values of a panel
    unit_gap: float = 5.0  # between a value and its unit
    centre_pad: float = 14.0  # each side inside the centre plate
    group_gap: float = 28.0  # between range and closing speed (each laid out as a panel's value)
    dim: RGBA = (205, 212, 220, 200)  # units and names
    faint: RGBA = (205, 212, 220, 190)  # the second system
    ink: RGBA = (235, 238, 242, 255)  # values
    bar_gap: float = 40.0  # layout = "bar": between a panel's values and the range
    bar_end: float = 16.0  # and between a callsign and the bar's end
    stain: float = 80.0  # how far from each end the aircraft's colour reaches into the bar
    stain_alpha: int = 170  # the colour at the very end


STRIP = StripLook()


@dataclass(frozen=True)
class CurvesLook:
    """Two values and their curves on one plate. Thin lines need more behind
    them than text does: its clear glass has more tint than the other plates'."""

    plate: RGBA = PLATE
    glass: Glass | None = GLASS
    font: str = "B612-Regular.ttf"
    bold: str = "B612-Bold.ttf"
    name_cap: float = 20.0
    value_cap: float = 46.0
    unit_cap: float = 21.0
    axis_cap: float = 20.0
    pad: float = 34.0
    gap: float = 15.0
    line: float = 5.0  # the curves
    dot: float = 8.0  # radius of a curve's end
    fade: float = 0.3  # video seconds (at the normal rate) a mark takes to come
    least: tuple[float, float] = (240.0, 80.0)  # smallest area of the curves
    dim: RGBA = (225, 231, 237, 235)
    grid: RGBA = (255, 255, 255, 60)
    mark: RGBA = (255, 255, 255, 155)


CURVES = CurvesLook()
CURVES_CLEAR = dataclasses.replace(CLEAR_GLASS, tint=(11, 15, 20, 145))


@dataclass(frozen=True)
class ChipLook:
    """C: the callsign in a square of the identity colour, on a soft shadow."""

    font: str = "BarlowSemiCondensed-Medium.ttf"
    chip: float = 30.0
    cap: float = 20.0
    leader: float = 1.5
    frame: float = 2.5  # state frame around the chip
    lengths: tuple[float, ...] = (50.0,)


CHIP = ChipLook()


@dataclass(frozen=True)
class ReadoutLook:
    plate: RGBA | None
    value_font: str
    small_font: str
    value_cap: float
    small_cap: float
    outline: float
    small_outline: float
    pad_x: float
    pad_y: float
    gap: float  # between a value and its unit or name
    group_gap: float  # between range and closing speed
    stacked: bool  # range above closing speed (outline look) or side by side
    line: float
    line_outline: float
    dash: tuple[float, float] | None
    glass: Glass | None = GLASS  # frosted plate, where there is a plate; None: the flat plate


READOUT_LOOKS = {
    "plate": ReadoutLook(
        plate=PLATE, value_font="B612-Regular.ttf", small_font="B612-Regular.ttf",
        value_cap=34.0, small_cap=24.0, outline=0.0, small_outline=0.0, pad_x=16.0, pad_y=14.0,
        gap=8.0, group_gap=24.0, stacked=False, line=1.5, line_outline=1.4, dash=None,
    ),
    "outline": ReadoutLook(
        plate=None, value_font="B612-Bold.ttf", small_font="B612-Bold.ttf", value_cap=36.0,
        small_cap=24.0, outline=3.2, small_outline=2.4, pad_x=6.0, pad_y=6.0, gap=9.0,
        group_gap=18.0, stacked=True, line=1.6, line_outline=1.6, dash=(12.0, 9.0),
    ),
}  # fmt: skip


@dataclass(frozen=True)
class TextLook:
    """Title or clock: face, case and how it stands out from the picture."""

    font: str
    sub_font: str
    caps: bool
    plate: RGBA | None
    shadow: Shadow | None
    outline: float
    sub_outline: float
    sub_color: RGBA
    pad_x: float = 16.0
    pad_y: float = 14.0
    line_gap: float = 18.0  # first line's baseline to the cap top of the second
    tabular: bool = False


def title_look(style: str, font: str, sub_font: str | None = None) -> TextLook:
    """``sub_font``: the second line's face in the shadow style (default: ``font``)."""
    if style == "plate":
        return TextLook("B612-Regular.ttf", "B612-Regular.ttf", True, PLATE, None, 0.0, 0.0, DIM,
                        line_gap=16.0)  # fmt: skip
    if style == "outline":
        return TextLook("B612-Bold.ttf", "B612-Bold.ttf", True, None, None, 3.2, 2.4,
                        (255, 255, 255, 255), line_gap=20.0)  # fmt: skip
    return TextLook(font, sub_font or font, False, None, SHADOW, 0.0, 0.0, SUBTITLE)


def clock_look(style: str, font: str) -> TextLook:
    look = title_look(style, font)
    return TextLook(look.font, look.sub_font, look.caps, look.plate, look.shadow, look.outline,
                    look.sub_outline, look.sub_color, look.pad_x, look.pad_y, look.line_gap,
                    tabular=True)  # fmt: skip


@dataclass(frozen=True)
class TrailLook:
    dot_radius: tuple[float, float] = (6.0, 2.5)  # newest, oldest
    dot_edge: float = 1.5
    line: float = 1.2  # the faint line under the dots
    line_alpha: int = 110
    line_edge: float = 0.9
    line_edge_alpha: int = 70
    outlined_line: float = 2.5  # A: fading outlined line
    outlined_edge: float = 1.0
    ribbon: float = 3.5  # C: tapering band, width now


TRAIL = TrailLook()
MARKER_LINE = 1.6


@dataclass(frozen=True)
class InsetLook:
    """The cockpit pictures over the strip's panels (``[overlay.inset]``);
    lengths in px at 1080 lines."""

    gap: float = 12.0  # between a picture and the panel under it
    aspect: float = 16 / 9  # the picture's width / height (as wide as the panel)
    tab_height: float = 30.0  # the callsign's tab in the picture's top corner
    tab_pad: float = 9.0  # each side of the callsign in its tab
    tab_font: str = "B612-Bold.ttf"
    tab_cap: float = 15.0
    name_cap: float = 18.0  # the callsign written on the picture (name = "text")
    name_pad: float = 14.0  # from the picture's corner
    symbols: float = 0.6  # the HUD symbols' size: as the HUD's on a frame this share of 1080 lines
    line: float = 2.5  # the edge of frame = "line"
    glass: Glass | None = GLASS  # rounded corners and rim; None: square corners (flat plates)


INSET = InsetLook()

MARKER_OUTLINE = 1.4
MARKER_ARM = 0.42  # each bracket's arm, a share of the half side
MARKER_RADIUS = 6.0  # the brackets' corner radius, px at 1080 lines
MARKER_REACH = 0.6  # how much further out (a share of the half side) the brackets start
