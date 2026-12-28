"""The scene file's [overlay] table: which 2D elements are drawn, and how.

Each element is a sub-table with ``show`` and, where a look was studied in
more than one way, a ``style`` that chooses the variant by name; the
variants not chosen stay available. Every option has a help comment after
it: ``flight-replay scene overlay`` lists them. The annotated example is in
docs/SCENE.md ("Overlay").
"""

from __future__ import annotations

import math
import re
from typing import ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from flight_replay.scene.scoring import ScoringRule

LABEL_ROWS = ("speed", "height", "g", "off_angle")


def take_old_names(data, renamed: dict[str, str]) -> tuple[object, list[str]]:
    """``data`` with each old key of ``renamed`` put under its name now, and
    the old keys that were used. An old key and its new one may both be
    given only when they say the same."""
    if not isinstance(data, dict) or not any(old in data for old in renamed):
        return data, []
    data = dict(data)
    used = []
    for old, new in renamed.items():
        if old not in data:
            continue
        value = data.pop(old)
        if new in data and data[new] != value:
            raise ValueError(
                f"{old} and {new} are the same setting and differ; set it once, as {new} "
                f"({old} is its old name)"
            )
        data[new] = value
        used.append(old)
    return data, used


class _Opts(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)

    # Keys that were renamed: old name to the name now. The old one still reads.
    RENAMED: ClassVar[dict[str, str]] = {}
    _old_names: list[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="wrap")
    @classmethod
    def _renamed(cls, data, handler):
        data, used = take_old_names(data, cls.RENAMED)
        self = handler(data)
        if used:
            self._old_names = used
        return self

    @property
    def old_names(self) -> list[str]:
        """The old key names this table was written with, as "old (now new)"."""
        return [f"{old} (now {self.RENAMED[old]})" for old in self._old_names]


class TitleOptions(_Opts):
    """Title and subtitle at the top left of the safe area."""

    show: bool = True  # draw the title (nothing is drawn while text and subtitle are empty)
    text: str = ""  # first line, as written (any language; Chinese falls back to Noto Sans TC)
    subtitle: str = ""  # second line, smaller
    style: Literal["shadow", "plate", "outline"] = Field(
        "shadow",
        description=(
            "shadow: no plate, mixed case, two sizes on a soft dark shadow; plate: capitals on a "
            "flat dark plate; outline: capitals with the HUD's dark outline"
        ),
    )
    font: str = Field(
        "B612-Bold.ttf",
        description=(
            "face of the shadow style's first line: a bundled file or a .ttf/.otf path (B612 as "
            "every value of the overlay; BarlowSemiCondensed-Medium.ttf as before 2026-12-24)"
        ),
    )
    subtitle_font: str | None = Field(
        None,
        description=(
            "face of the shadow style's second line (default: B612-Regular.ttf under the "
            "default `font`, else `font`; BarlowSemiCondensed-Medium.ttf before 2026-12-24)"
        ),
    )

    def second_font(self) -> str:
        """The second line's face: its own, or the one that goes with ``font``."""
        if self.subtitle_font is not None:
            return self.subtitle_font
        return "B612-Regular.ttf" if self.font == "B612-Bold.ttf" else self.font

    cap: float = Field(30.0, gt=4, le=200)  # cap height of the first line, px at 1080 lines
    subtitle_cap: float = Field(
        20.0,
        gt=4,
        le=200,
        description="cap height of the second line, px at 1080 lines",
    )


class ClockOptions(_Opts):
    """Flight time at the top right of the safe area, on the title's first baseline."""

    show: bool = True  # draw the clock
    style: Literal["shadow", "plate", "outline"] = Field(
        "shadow",
        description=(
            "as the title's styles: shadow matches the shadow title; plate is the data-block look"
        ),
    )
    decimals: int = Field(1, ge=0, le=2)  # digits after the seconds' point
    font: str = Field(
        "B612-Bold.ttf",
        description=(
            "face of the shadow style, digits in cells of one width (B612 as the title; "
            "BarlowSemiCondensed-Medium.ttf as before 2026-12-24)"
        ),
    )
    cap: float = Field(30.0, gt=4, le=200)  # cap height, px at 1080 lines


class TempoOptions(_Opts):
    """How slow motion ([[tempo]]) and holds ([[hold]]) show; nothing is
    drawn in a scene without them. Every cue eases in and out with the
    rate; nothing flashes."""

    show: bool = True  # show the tempo cue and captions
    style: Literal["readout", "boxed", "bars", "desaturate", "vignette", "tape", "none"] = Field(
        "readout",
        description=(
            "readout: the rate next to the clock only; boxed: and a box round the clock "
            "while slowed (a changed value); bars: and thin dark bars easing in at the top and "
            "bottom of the picture; desaturate: and the ground and sky lose some colour (the "
            "aircraft keep theirs); vignette: and the corners darken a little; tape: and a "
            "time tape at the bottom whose ticks (flight seconds) spread apart as the flight "
            "slows and stand still in a hold; none: no cue (captions only)"
        ),
    )
    readout: bool = True  # the rate next to the clock (all styles but none)
    readout_style: Literal["capsule", "tab", "text", "large", "plate"] = Field(
        "capsule",
        description=(
            "how the rate stands out: capsule (white on a small capsule of glass beside the "
            "clock, the material of the strip's bar; chosen 2026-12-24); tab (dark on a solid "
            "tab of its colour, joined to a "
            "glass plate under the clock, like a callsign's tab; chosen 2026-12-15); text (the "
            "clock's face, as before 0.9.1); large (bold, half "
            "as big again, a heavier edge); plate (bold on a glass plate of its own, like the "
            "tags)"
        ),
    )
    format: Literal["fraction", "decimal"] = "fraction"  # rate as 1/4 or as 0.25, with a times sign
    hold_text: str = "FREEZE"  # the readout during a hold
    color: str = Field(
        "#4FE3F0",
        pattern=r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$",
        description=(
            "colour of the rate readout, #RRGGBB: cyan, which nothing else in the picture "
            "uses, so it reads as its own kind of information (#FFFFFF for the clock's white); "
            'readout_style = "capsule" writes in white on its glass and does not use it'
        ),
    )
    cap: float = Field(24.0, gt=4, le=200)  # cap height of the readout, px at 1080 lines
    amount: float = Field(1.0, ge=0, le=2)  # picture treatment's strength at full cue (1: as made)
    captions: bool = True  # show the caption lines of [[tempo]] and [[hold]] tables
    caption_cap: float = Field(26.0, gt=4, le=200)  # cap height of a caption, px at 1080 lines


class LabelOptions(_Opts):
    """A data block next to each aircraft, joined to it by a leader."""

    RENAMED: ClassVar[dict[str, str]] = {"hit": "opponent", "aim_zero": "score_zero"}

    show: bool = True  # draw the labels
    style: Literal["auto", "tag", "block", "outline", "chip"] = Field(
        "auto",
        description=(
            "tag: the aircraft's SCORE time, with its colour and callsign as `identity` and "
            "`callsign` say, the values being in the bottom strip; block: rows on a flat dark "
            "plate with an identity bar on the leader side; outline: the HUD's outlined type, no "
            "plate; chip: the callsign in a colour chip only; auto: tag when the strip shows, else "
            "block"
        ),
    )
    rows: list[Literal["speed", "height", "g", "off_angle"]] = Field(
        default_factory=lambda: list(LABEL_ROWS),
        description="readouts, two to a row, in this order (block and outline styles)",
    )
    speed: Literal["auto", "air", "ground"] = Field(
        "auto",
        description=(
            "speed row: air (the file's airspeed: IAS, CAS, TAS or the custom Kts), ground "
            "(from the track), or auto (air when the file has it, else ground)"
        ),
    )
    role: Literal["pilot", "name", "none"] = Field(
        "pilot",
        description=(
            "small text after the callsign (block and outline styles): the aircraft's role (its "
            "[[aircraft]] role, else the ACMI Pilot), its ACMI Name (the aircraft type), or nothing"
        ),
    )
    score: bool = Field(
        True,
        description=(
            "SCORE: own scoring time with a rule to the winning time, green while scoring, boxed "
            "in white on a win; in a block once above zero, in a tag always (faint at zero)"
        ),
    )
    opponent: bool = Field(
        True,
        description=(
            "OPP (block and outline styles): time the opponent has had this aircraft in its zone, "
            "on the SCORE row; amber OPP value while it grows"
        ),
    )
    callsign: bool | None = Field(
        None,
        description=(
            "tag: the callsign beside the SCORE time (in the tab with identity = tab); false "
            "leaves it out; default: left out where the strip names the "
            "aircraft, shown without the strip"
        ),
    )
    backing: Literal["shadow", "plate"] = Field(
        "shadow",
        description=(
            "tag: what its text stands on: shadow (no plate, a soft dark shadow under the text; "
            "chosen 2026-12-24) or plate (the plate [overlay] plate chooses, as before)"
        ),
    )
    identity: Literal["stain", "leader", "tab"] = Field(
        "stain",
        description=(
            "tag: where the aircraft's colour is: stain (no leader: the tag is a capsule of the "
            "plates' glass, as the strip's bar, stained with the colour at the end beside the "
            "aircraft; the stain runs along the glass while the tag passes the aircraft; backing "
            "is not used; chosen 2026-12-24), leader (the leader line to the aircraft is drawn "
            "in it) or tab (a tab of the colour on the leader side, as before)"
        ),
    )
    score_zero: Literal["faint", "hide"] = Field(
        "faint",
        description=(
            "a tag's SCORE while it is zero: faint shows it quiet; hide leaves it out until "
            "the aircraft first scores (the tab or callsign alone; a tag with neither, as the "
            "default stained capsule without a callsign, is then not drawn)"
        ),
    )
    size: float = Field(
        1.0,
        gt=0,
        le=4,
        description=(
            "size of the labels at the aircraft (every style), times the style's own: text, "
            "plates, tabs and lines; the leader lengths stay as leaders says"
        ),
    )
    win: Literal["word", "box"] = Field(
        "word",
        description=(
            "how a tag shows its win: word says WIN in the SCORE value's size, in the green of "
            "scoring, with the time small after it; box keeps SCORE and boxes the time in white, "
            "as in 0.6"
        ),
    )
    bar: Literal["identity", "state"] = Field(
        "identity",
        description=(
            "colour of the block's identity bar (block and outline styles): identity keeps the "
            "aircraft's colour, so it is known by its colour while it scores or is scored on (the "
            "SCORE and OPP values turn green and amber); state turns the bar green while scoring "
            "and amber while scored on, as in 0.5"
        ),
    )
    leaders: list[float] | None = Field(
        None,
        description=(
            "leader lengths tried, px at 1080 lines, in every style (default: the style's own: "
            "[70, 110, 150] for tag, block and outline, [50] for chip)"
        ),
    )
    gap: float = Field(
        8.0,
        ge=0,
        description="space between the aircraft and the start of the leader, px at 1080 lines",
    )
    offscreen: Literal["edge", "hide"] = Field(
        "edge",
        description=(
            "an aircraft outside the frame but in front of the camera: edge keeps its label at "
            "the frame's edge, the leader pointing to where the aircraft left; hide leaves the "
            "label out (behind the camera there is never a label)"
        ),
    )

    @field_validator("leaders")
    @classmethod
    def _leaders(cls, v):
        if v is None:
            return v
        if not v or any(not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError("give one or more positive lengths, e.g. [70, 110, 150]")
        return sorted(v)


class LineOfSightOptions(_Opts):
    """The line between the two aircraft of the game, with range and closing speed."""

    show: bool = True  # draw the line
    readout: Literal["auto"] | bool = Field(
        "auto",
        description=(
            "range and closing speed on the line: auto shows them there unless the bottom strip "
            "shows them"
        ),
    )
    style: Literal["plate", "outline"] = Field(
        "plate",
        description=(
            "plate: solid line, readout on a small plate; outline: dashed outlined line, outlined "
            "readout"
        ),
    )


class MarkerOptions(_Opts):
    """A mark around the aircraft being scored on."""

    RENAMED: ClassVar[dict[str, str]] = {"lock": "close_time"}

    show: bool = True  # draw it while an aircraft scores
    pad: float = Field(14.0, ge=0)  # space between the aircraft and the mark, px at 1080 lines
    style: Literal["brackets", "square"] = Field(
        "brackets",
        description=(
            "brackets: four rounded corners, the aircraft clear between them; square: a plain "
            "square, as in 0.6"
        ),
    )
    color: Literal["white", "scorer"] = Field(
        "white",
        description=(
            "colour of the mark: white, or scorer, the colour of the aircraft that scores (the "
            "mark's dark outline keeps it readable)"
        ),
    )
    close_time: float = Field(
        0.25,
        ge=0,
        description=(
            "the mark closes in on the aircraft over this many seconds of video at normal speed "
            "when the zone takes it, then holds still (0: it appears in place)"
        ),
    )


class TrailOptions(_Opts):
    """Where each aircraft has been, drawn in 2D under the aircraft."""

    style: Literal["dots", "line", "ribbon", "3d", "none"] = Field(
        "line",
        description=(
            "line: a fading outlined line; dots: a faint line with a dot every second (radar "
            "history); ribbon: a tapering band; 3d: the renderer's own trail; none"
        ),
    )
    every: float = Field(1.0, gt=0)  # dots: seconds between dots
    length: float | None = Field(None, ge=0)  # seconds of trail (default: each aircraft's trail)
    plates: Literal["under", "cut"] = Field(
        "under",
        description=(
            "a trail that meets a tag or the strip: under (it runs under their glass, which "
            "blurs it; where they have no glass it is cut as before; chosen 2026-12-24) or cut "
            "(it stops at a rectangle a little larger than the block, as before)"
        ),
    )


class StripOptions(_Opts):
    """A head-to-head strip along the bottom of a pursuit game: each aircraft's values
    in a panel at its side (the first of the pair on the left) and range and
    closing speed between them; the labels keep off it."""

    show: bool = True  # draw it (only for exactly two aircraft with a scoring pair)
    rows: list[Literal["speed", "height", "g", "off_angle"]] = Field(
        default_factory=lambda: ["speed", "height"],
        description=(
            "values in each panel, in this order, of speed, height, g, off_angle (speed as "
            "[overlay.label] speed chooses)"
        ),
    )
    range: bool = True  # range and closing speed between the panels
    layout: Literal["bar", "panels"] = Field(
        "bar",
        description=(
            "bar: the two panels and the range side by side on one short bar of glass in the "
            "middle, each end stained with its aircraft's colour (chosen 2026-12-24); panels: "
            "a plate per aircraft at the sides with a tab of its colour and the range on a plate "
            "of its own in the middle, as before"
        ),
    )
    second: Literal["auto", "metric", "aviation", "none"] = Field(
        "auto",
        description=(
            "each speed, height, range and closing speed also in the other system, small under it: "
            "auto is aviation (kt, ft) under metric units and metric (m/s, m) under aviation; "
            "a unit the same in both (range in m with aviation units) is shown once; none "
            "shows one system only"
        ),
    )


class CurveMark(_Opts):
    """A moment marked on the time axis of [overlay.curves]."""

    at: float = Field(ge=0)  # flight time, seconds
    text: str = Field(min_length=1)  # a word or two


class CurvesOptions(_Opts):
    """Two named values of one aircraft and their curves on one plate along the
    bottom: any two channels of the file, for example a true value and what an
    instrument read. The curves grow with the flight; nothing later than the
    frame is drawn. In a pursuit game it takes the strip's place."""

    show: bool = False  # draw it (needs channels)
    aircraft: str | None = None  # ACMI id of the aircraft (default: the scene's first)
    channels: list[str] = Field(
        default_factory=list,
        description="the two channels, for example alt.agl, airspeed.tas or user.NAME for a "
        "property NAME of the file; both in one unit",
    )
    names: list[str] = Field(
        default_factory=list, description="what the two are called (default: the channels' names)"
    )
    colors: list[str] = Field(
        default_factory=lambda: ["#ffffff", "#ff9646"],
        description="colours of the two values and their curves",
    )
    unit: str = ""  # the unit written after the values and over their axis
    scale: float = 1.0  # shown value = channel's value times this
    second_unit: str = ""  # each value also in this unit, small after the first (empty: not)
    second_scale: float = 1.0  # value in the second unit = shown value times this
    decimals: int = Field(0, ge=0, le=2)  # digits after the values' point
    low: float | None = None  # lower end of the values' axis (default: from the data)
    high: float | None = None  # upper end of the values' axis (default: from the data)
    start: float | None = Field(None, ge=0)  # flight time the axis starts at (default: 0)
    end: float | None = Field(None, gt=0)  # flight time the axis ends at (default: the file's end)
    zero: float | None = None  # flight time written as 0 s on the axis (default: start)
    gap: float | None = Field(
        None, gt=0,
        description="no value and no curve between two samples further apart than this, seconds "
        "(default: the file's samples are joined however far apart, as ACMI means them)",
    )  # fmt: skip
    marks: list[CurveMark] = Field(
        default_factory=list,
        description="moments on the time axis, shown from their time on: [{ at = 12.0, "
        'text = "climbs" }]',
    )
    height: float = Field(336.0, ge=200, le=600)  # the plate's height, px at 1080 lines

    def shown_names(self) -> list[str]:
        return self.names or self.channels

    @field_validator("colors")
    @classmethod
    def _colors(cls, v):
        if len(v) != 2 or not all(re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in v):
            raise ValueError('give two colours, e.g. ["#ffffff", "#ff9646"]')
        return v

    @model_validator(mode="after")
    def _two(self):
        if (self.show or self.channels) and len(self.channels) != 2:
            raise ValueError('channels: give two, e.g. ["alt.agl", "user.Altimeter"]')
        if self.names and len(self.names) != 2:
            raise ValueError("names: give two, one for each channel")
        return self


class InsetOptions(_Opts):
    """A small picture (16:9) of the view from an aircraft: from its cockpit,
    the centre on its nose axis, or from the camera its model mounts
    ([models.NAME.view]), with a few HUD symbols over it. Above the strip's
    panels, as wide as they are (only with the strip: a pursuit game of two), or in
    the bottom corners of the safe area (any scene: the pair, else the first
    two aircraft)."""

    show: bool = False  # draw the pictures (each renders the 3D scene once more a frame)
    place: Literal["panels", "corners"] = Field(
        "panels",
        description="where: panels puts them above the strip's panels, and draws none without "
        "the strip (with [overlay.strip] layout = bar the panels are in the middle, and the "
        "pictures go to the bottom corners beside the bar); corners puts them in the bottom "
        "corners of the safe area, strip or not",
    )
    width: float = Field(480.0, ge=160, le=900)  # a corner picture's width, px at 1080 lines
    aircraft: Literal["both", "first", "second"] = Field(
        "both",
        description="whose cockpit: both, or only the first or the second of the pair (the "
        "first's picture is on the left, over its panel)",
    )
    fov: float = Field(80.0, ge=20, le=120)  # horizontal field of view, degrees
    symbols: Literal["lean", "full", "minimal", "none"] = Field(
        "lean",
        description=(
            "the HUD over the picture, from the HUD of the onboard video: lean is the horizon, "
            "pitch bars every 10 degrees labelled at 20, the flight path marker and the nose "
            "symbol; full labels every bar and adds the roll scale; minimal is the horizon, "
            "flight path marker and nose symbol; none draws no symbols"
        ),
    )
    cone: bool = True  # the aircraft's own scoring cone, seen from inside as a ring round the nose
    name: Literal["none", "text", "tab"] = Field(
        "none",
        description=(
            "whose picture it is, in its top outer corner: none (chosen 2026-12-24: the edge's "
            "colour and the strip say so; the outside view as a small picture keeps "
            "its 3D), text (the callsign in white on a soft shadow) or tab (white on a tab of "
            "the aircraft's colour, as before)"
        ),
    )
    frame: Literal["line", "glass"] = Field(
        "line",
        description="the picture's edge: line is a line in the aircraft's colour (chosen "
        "2026-12-24); glass is a light rim as the glass plates have",
    )
    main: Literal["scene", "cockpit"] = Field(
        "scene",
        description=(
            "the large picture: scene is the outside 3D view (the shots' cameras) with the "
            "cockpit pictures small; cockpit is one aircraft's cockpit view filling the frame "
            "with the HUD symbols over it, and the outside view small above its panel"
        ),
    )
    whose: Literal["first", "second"] = Field(
        "first",
        description="with main = cockpit: whose cockpit fills the frame, the first or the "
        "second of the pair (its panel is on the left or the right)",
    )
    split: bool = Field(
        False,
        description="side by side, half each: the outside view on the left, the cockpit of "
        "whose on the right with the HUD symbols (main_symbols), the strip across both; no "
        "small pictures",
    )
    main_symbols: Literal["hud", "full", "lean", "minimal", "none"] = Field(
        "hud",
        description="the HUD over the large cockpit picture (main = cockpit, or split): hud "
        "is the onboard video's HUD trimmed (attitude, heading, speed and height tapes, no "
        "readouts or commands); full, lean, minimal and none are the sets of symbols",
    )
    camera: Literal["above", "corners", "none"] = Field(
        "above",
        description=(
            "how the framing cameras (fit, top, fixed with zoom, and blends) keep the aircraft "
            "from under the pictures: above keeps them above the pictures' top edge across the "
            "whole width and frames them in the middle of the band above it; corners keeps them "
            "out of the two pictures only (they may pass between them, the camera moves back "
            "less often but further); none leaves the framing as without the pictures"
        ),
    )

    @model_validator(mode="after")
    def _whose(self):
        if self.split and self.main == "cockpit":
            raise ValueError(
                "split already shows the outside view and the cockpit half each: leave main "
                "as scene"
            )
        if self.main == "cockpit" and self.aircraft not in ("both", self.whose):
            raise ValueError(
                f"main = cockpit shows the outside view over the {self.whose} aircraft's "
                f"panel, but aircraft = {self.aircraft} has no picture there: use aircraft = "
                f'"both" or "{self.whose}"'
            )
        return self


class ScoringOptions(_Opts):
    """Deprecated: the scene file's top-level [scoring] table. These keys still
    work there as aliases (they must agree with [scoring] and [cone]); an
    overlay made without a scene uses them as its rule."""

    half_angle: float = Field(10.0, gt=0, lt=90)  # deprecated: [scoring] half_angle
    min_range: float = Field(20.0, ge=0)  # deprecated: [scoring] min_range
    max_range: float = Field(40.0, gt=0)  # deprecated: [scoring] max_range
    win_time: float = Field(1.0, gt=0)  # deprecated: [scoring] win_time
    source: Literal["auto", "file", "computed"] = Field(
        "auto", description="deprecated: [scoring] source"
    )

    @model_validator(mode="after")
    def _ranges(self):
        both = {"min_range", "max_range"} <= self.model_fields_set
        if both and self.max_range <= self.min_range:
            raise ValueError(
                f"max_range ({self.max_range:g}) must be larger than min_range ({self.min_range:g})"
            )
        return self

    def rule(self) -> ScoringRule:
        return ScoringRule(self.half_angle, self.min_range, self.max_range, self.win_time)


class PlacementOptions(_Opts):
    """How labels and the readout find their place and move."""

    dwell: float = Field(
        1.0,
        ge=0,
        description=(
            "shortest rest of a block after it arrives before it moves again, video s, unless "
            "staying would cover an aircraft (0.2: as in 0.4, whose dwell 0.5 counted the 0.3 s "
            "move)"
        ),
    )
    ease: float = Field(0.3, ge=0)  # shortest time a block takes to move to a new place, video s
    max_speed: float = Field(
        360.0,
        ge=0,
        description=(
            "fastest a block moves relative to its aircraft, px at 1080 lines per video second: "
            "a move lasts long enough to stay under it, and the correction and the way back "
            "after a cut keep to it too (0: no limit, as in 0.4)"
        ),
    )
    switch_cost: float = Field(
        400.0,
        ge=0,
        description=(
            "how much the plan dislikes moving a block: the higher, the longer a block stays "
            "where it is (150: as in 0.4)"
        ),
    )
    correction: Literal["steady", "shortest"] = Field(
        "steady",
        description=(
            "what keeps blocks clear of what the plan could not avoid: steady works out each "
            "block's way over the whole file before drawing, so it sets off in time to go round "
            "an aircraft or another block and never moves faster than max_speed; shortest "
            "moves each box the least distance in each frame on its own, as in 0.4 (it may "
            "throw a block to the other side of an aircraft from one frame to the next; it "
            "needs cut = jump)"
        ),
    )
    cut: Literal["hold", "fade", "jump"] = Field(
        "hold",
        description=(
            "a block at a camera cut: hold keeps it where it was on the screen when that is "
            "clear and not far from its place after the cut, then glides it to its place "
            "(else it fades); fade fades it out before the cut and in at its new place "
            "after; jump puts it at its new place at once, as in 0.4"
        ),
    )
    fade: float = Field(
        0.2,
        gt=0,
        le=2,
        description=(
            "cut = fade (and hold when it cannot hold): video s of fading out, and again in"
        ),
    )
    safe_area: float = Field(
        0.05,
        ge=0,
        lt=0.25,
        description="margin kept free at each edge, share of the frame size",
    )
    cache: bool = Field(
        True,
        description=(
            "keep each plan in the cache folder ($FLIGHT_REPLAY_DATA/cache/overlay), keyed by "
            "everything it depends on, so a later frame, preview or clip of the scene starts "
            "at once"
        ),
    )

    @model_validator(mode="after")
    def _steady_or_as_before(self):
        if self.correction == "shortest" and self.cut != "jump":
            raise ValueError('correction = "shortest" needs cut = "jump"')
        if self.correction == "steady" and self.max_speed <= 0:
            raise ValueError('correction = "steady" needs max_speed > 0')
        return self


class OverlayConfig(_Opts):
    """[overlay]: the 2D information layer over the 3D scene."""

    RENAMED: ClassVar[dict[str, str]] = {"designator": "marker"}

    show: bool = True  # false: no overlay (as --no-overlay)
    units: Literal["aviation", "metric"] = "metric"  # metric: m/s and m; aviation: kt and ft
    case: Literal["mixed", "caps"] = Field(
        "mixed",
        description=(
            "mixed: units in lower case (m/s, m, kt) and Score, Opp, Angle (chosen 2026-12-24); "
            "caps: M/S, M, KT and SCORE, OPP, ANGLE, as before"
        ),
    )
    range_unit: Literal["auto", "m", "ft"] = Field(
        "auto",
        description=(
            "unit of the range: auto follows units (m with metric, ft with aviation), as a "
            "plane's HUD keeps one system"
        ),
    )
    speed_unit: Literal["auto", "kt", "km/h", "m/s"] = Field(
        "auto",
        description=(
            "unit of speed and closing speed (and of the speed tape of the HUD over a large "
            "cockpit picture): auto follows units (m/s with metric, kt with aviation); the small "
            "second value under it stays the other system's, and is left out where it would be "
            "the same unit (m/s under m/s)"
        ),
    )
    pair: list[str] | None = Field(
        None,
        description="deprecated: [scoring] pair, the ACMI ids of the game's two aircraft",
    )
    digit_rate: float = Field(4.0, gt=0, le=30)  # most changes of a readout's digits per second
    plate: Literal["clear", "glass", "flat"] = Field(
        "clear",
        description=(
            "the plates of tags, the strip, blocks, the range readout and the tempo tab: clear "
            "(chosen 2026-12-15) is light frosted glass (what is under it blurred and its colour "
            "a little richer, a light tint, rounded corners, a light rim, a soft shadow under "
            "its text; coloured tabs with a soft light from the top); glass is the darker frosted "
            "glass of 0.6.1 to 0.9.0 (more tint, less blur); flat is translucent with square "
            "corners, as in 0.6"
        ),
    )
    title: TitleOptions = Field(default_factory=TitleOptions)  # [overlay.title]
    clock: ClockOptions = Field(default_factory=ClockOptions)  # [overlay.clock]
    tempo: TempoOptions = Field(default_factory=TempoOptions)  # [overlay.tempo]
    label: LabelOptions = Field(default_factory=LabelOptions)  # [overlay.label]
    line_of_sight: LineOfSightOptions = Field(
        default_factory=LineOfSightOptions,
        description="[overlay.line_of_sight]",
    )
    marker: MarkerOptions = Field(default_factory=MarkerOptions)  # [overlay.marker]
    trail: TrailOptions = Field(default_factory=TrailOptions)  # [overlay.trail]
    strip: StripOptions = Field(default_factory=StripOptions)  # [overlay.strip]
    curves: CurvesOptions = Field(default_factory=CurvesOptions)  # [overlay.curves]
    inset: InsetOptions = Field(default_factory=InsetOptions)  # [overlay.inset]
    scoring: ScoringOptions = Field(default_factory=ScoringOptions)  # deprecated: [scoring]
    placement: PlacementOptions = Field(default_factory=PlacementOptions)  # [overlay.placement]

    @field_validator("pair", mode="before")
    @classmethod
    def _pair(cls, v):
        if v is None:
            return v
        if not isinstance(v, (list, tuple)):
            raise ValueError('give two different ACMI ids, e.g. ["101", "102"]')
        v = [str(x) if isinstance(x, int) and not isinstance(x, bool) else x for x in v]
        if len(v) != 2 or v[0] == v[1]:
            raise ValueError('give two different ACMI ids, e.g. ["101", "102"]')
        return v


SECTIONS = {
    "overlay": OverlayConfig,
    "overlay.title": TitleOptions,
    "overlay.clock": ClockOptions,
    "overlay.label": LabelOptions,
    "overlay.line_of_sight": LineOfSightOptions,
    "overlay.marker": MarkerOptions,
    "overlay.trail": TrailOptions,
    "overlay.strip": StripOptions,
    "overlay.curves": CurvesOptions,
    "overlay.inset": InsetOptions,
    "overlay.scoring": ScoringOptions,
    "overlay.placement": PlacementOptions,
    "overlay.tempo": TempoOptions,
}


def describe_overlay() -> list[dict]:
    """Every [overlay] table with its options, for ``flight-replay scene overlay``."""
    import inspect

    from flight_replay.hud.catalogue import describe_options

    out = []
    for name, cls in SECTIONS.items():
        options = describe_options(cls)
        if cls is OverlayConfig:
            options = [o for o in options if o["name"] not in SECTIONS_KEYS]
        doc = inspect.getdoc(cls) or ""
        out.append({"table": name, "summary": " ".join(doc.split()), "options": options})
    return out


SECTIONS_KEYS = {k.split(".", 1)[1] for k in SECTIONS if "." in k}


def old_names(overlay: OverlayConfig | None) -> list[str]:
    """Every old key name the [overlay] table was written with, each as
    "overlay.label.hit (now opponent)"."""
    if overlay is None:
        return []
    out = [f"overlay.{n}" for n in overlay.old_names]
    for table in ("label", "marker"):
        out += [f"overlay.{table}.{n}" for n in getattr(overlay, table).old_names]
    return out
