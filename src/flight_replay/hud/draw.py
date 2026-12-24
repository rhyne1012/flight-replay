"""Outlined drawing: the single way HUD elements put marks on the canvas.

Elements record primitives on a ``Pen``; ``Pen.flush`` draws them in two
passes, every dark outline first and every colour on top, so the outline
of one mark never cuts through another mark of the same group. Elements call
``flush`` to start a new group that must cover what came before (a readout
box over a tape scale).

The 3D scene's overlay uses a few more options of the same marks: an outline
width and colour per mark (``outline``, ``edge``; 0 = no outline), stroke
caps, a soft shadow under text instead of an outline, text in any ``Face``
(hud/typeset.py) placed by its baseline, solid fills and dots, and
``Layer``: a transparent layer that can be cut by a coverage mask before it
is laid over the frame. Their defaults leave the HUD's marks as they were.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import skia

from flight_replay.hud.style import RGBA, Style
from flight_replay.hud.typeset import Face

Point = tuple[float, float]
Rect = tuple[float, float, float, float]

_CAPS = {"round": skia.Paint.kRound_Cap, "butt": skia.Paint.kButt_Cap,
         "square": skia.Paint.kSquare_Cap}  # fmt: skip


@dataclass(frozen=True)
class Shadow:
    """A soft dark shadow under text, centred on it: ``sigma`` is the blur, pixels."""

    color: RGBA = (0, 0, 0, 150)
    sigma: float = 2.5


def _color(c: RGBA) -> int:
    return skia.ColorSetARGB(c[3], c[0], c[1], c[2])


@dataclass(frozen=True)
class Glass:
    """A plate of frosted glass: what is under it blurred, a dark tint over
    that, a soft light from the top and a thin rim, brighter at the top, with
    rounded corners. Lengths are px at 1080 lines (``Pen.plate`` scales
    them); alphas are 0 to 1."""

    tint: RGBA = (11, 15, 20, 140)  # #0B0F14 at 55 %: white text keeps its contrast over sky
    radius: float = 10.0  # corner radius
    blur: float = 10.0  # blur of what is under the plate (Gaussian sigma)
    sheen: float = 0.10  # white at the top edge, fading to none at the bottom
    rim: float = 1.0  # rim width
    rim_top: float = 0.38  # rim's white at the top edge
    rim_bottom: float = 0.10  # and at the bottom edge
    tab_sheen: float = 0.22  # white at the top of a coloured tab, gone at 60 % of its height
    saturation: float = 1.0  # colour of what is under it, times this (1: as it is)


@dataclass
class _Prim:
    kind: str  # "stroke", "fill", "text", "backing", "image", "glass", "sheen", "wash"
    path: skia.Path | None
    color: RGBA
    width: float
    dash: tuple[float, float] | None
    clip: skia.Rect | skia.Path | None
    fill: RGBA | None = None
    blob: skia.TextBlob | None = None
    pos: Point = (0.0, 0.0)
    outlined: bool = True
    image: skia.Image | None = None
    matrix: skia.Matrix | None = None
    outline: float | None = None  # outline width each side, px (None: the style's)
    edge: RGBA | None = None  # outline colour (None: the style's)
    cap: str = "round"
    shadow: Shadow | None = None
    glass: Glass | None = None  # "glass": its look (lengths already scaled)
    rect: tuple[float, float, float, float] | None = None  # "glass", "sheen": the box


class Pen:
    def __init__(self, canvas: skia.Canvas, style: Style) -> None:
        self.canvas = canvas
        self.style = style
        self._prims: list[_Prim] = []
        self._clip: skia.Rect | skia.Path | None = None
        self._fonts: dict[float, skia.Font] = {}
        self._opacity = 1.0
        # a soft shadow for text written with no edge (outline 0, no shadow):
        # set where light plates need it to keep text legible over bright ground
        self.plain_shadow: Shadow | None = None

    # --- state ------------------------------------------------------------

    @contextmanager
    def clip(self, rect: tuple[float, float, float, float]) -> Iterator[None]:
        """Clip subsequent marks to (x0, y0, x1, y1)."""
        previous = self._clip
        self._clip = skia.Rect.MakeLTRB(*rect)
        try:
            yield
        finally:
            self._clip = previous

    @contextmanager
    def clip_circle(self, center: Point, radius: float) -> Iterator[None]:
        """Clip subsequent marks to a circle."""
        previous = self._clip
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self._clip = path
        try:
            yield
        finally:
            self._clip = previous

    @contextmanager
    def opacity(self, alpha: float) -> Iterator[None]:
        """Marks flushed inside are laid over the canvas as one group at
        ``alpha`` (0 to 1): a fading element keeps its outlines under its
        colours instead of showing through them."""
        previous = self._opacity
        self._opacity = previous * min(max(alpha, 0.0), 1.0)
        try:
            yield
        finally:
            self._opacity = previous

    def font(self, size: float) -> skia.Font:
        f = self._fonts.get(size)
        if f is None:
            f = skia.Font(self.style.typeface, size)
            f.setEdging(skia.Font.Edging.kAntiAlias)
            f.setSubpixel(True)
            self._fonts[size] = f
        return f

    def text_width(self, text: str, size: float) -> float:
        return self.font(size).measureText(text)

    # --- primitives -------------------------------------------------------

    def line(
        self,
        p0: Point,
        p1: Point,
        color: RGBA | None = None,
        width: float | None = None,
        dash: tuple[float, float] | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        self.polyline([p0, p1], color, width, dash=dash, outline=outline, edge=edge, cap=cap)

    def polyline(
        self,
        points: Sequence[Point] | np.ndarray,
        color: RGBA | None = None,
        width: float | None = None,
        closed: bool = False,
        dash: tuple[float, float] | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        pts = np.asarray(points, dtype=float)
        if len(pts) < 2:
            return
        path = skia.Path()
        path.moveTo(*pts[0])
        for p in pts[1:]:
            path.lineTo(*p)
        if closed:
            path.close()
        self._stroke(path, color, width, dash, outline=outline, edge=edge, cap=cap)

    def path(
        self,
        path: skia.Path,
        color: RGBA | None = None,
        width: float | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        """An outlined stroke along any path (curves included)."""
        self._stroke(path, color, width, None, outline=outline, edge=edge, cap=cap)

    def shape(
        self,
        points: Sequence[Point] | np.ndarray,
        color: RGBA | None = None,
        fill: RGBA | None = None,
        width: float | None = None,
    ) -> None:
        """Closed polygon with an outlined border and an optional fill."""
        pts = np.asarray(points, dtype=float)
        path = skia.Path()
        path.moveTo(*pts[0])
        for p in pts[1:]:
            path.lineTo(*p)
        path.close()
        self._prims.append(
            _Prim(
                "fill",
                path,
                color or self.style.primary,
                width or self.style.line,
                None,
                self._clip,
                fill=fill,
            )
        )

    def circle(
        self, center: Point, radius: float, color: RGBA | None = None, width: float | None = None
    ) -> None:
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self._stroke(path, color, width, None)

    def arc(
        self,
        center: Point,
        radius: float,
        start_deg: float,
        sweep_deg: float,
        color: RGBA | None = None,
        width: float | None = None,
    ) -> None:
        """Arc; angles in degrees clockwise from the +x axis (skia convention)."""
        path = skia.Path()
        oval = skia.Rect.MakeXYWH(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)
        path.addArc(oval, start_deg, sweep_deg)
        self._stroke(path, color, width, None)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float | None = None,
        color: RGBA | None = None,
        align: str = "left",
        valign: str = "middle",
    ) -> float:
        """Draw text; ``valign`` middle centres capital letters on ``y``. Returns width."""
        size = size or self.style.text_normal
        font = self.font(size)
        width = font.measureText(text)
        if align == "center":
            x -= width / 2
        elif align == "right":
            x -= width
        cap = font.getMetrics().fCapHeight
        if valign == "middle":
            y += cap / 2
        elif valign == "top":
            y += cap
        blob = skia.TextBlob.MakeFromString(text, font)
        self._prims.append(
            _Prim(
                "text",
                None,
                color or self.style.primary,
                0.0,
                None,
                self._clip,
                blob=blob,
                pos=(x, y),
            )
        )
        return width

    def backing(
        self,
        rect: tuple[float, float, float, float],
        color: RGBA | None = None,
        radius: float = 0.0,
    ) -> None:
        """Translucent fill behind a group of marks; no outline."""
        path = skia.Path()
        r = skia.Rect.MakeLTRB(*rect)
        if radius > 0:
            path.addRoundRect(r, radius, radius)
        else:
            path.addRect(r)
        self._prims.append(
            _Prim(
                "backing", path, color or self.style.backing, 0.0, None, self._clip, outlined=False
            )
        )

    def image(self, image: skia.Image, matrix: skia.Matrix, opacity: float = 1.0) -> None:
        """A picture (map tiles) placed by ``matrix``; drawn with the backings, under every mark."""
        alpha = round(255 * min(max(opacity, 0.0), 1.0))
        self._prims.append(
            _Prim(
                "image",
                None,
                (255, 255, 255, alpha),
                0.0,
                None,
                self._clip,
                outlined=False,
                image=image,
                matrix=matrix,
            )
        )

    def _stroke(
        self,
        path: skia.Path,
        color: RGBA | None,
        width: float | None,
        dash: tuple[float, float] | None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        self._prims.append(
            _Prim(
                "stroke",
                path,
                color or self.style.primary,
                width or self.style.line,
                dash,
                self._clip,
                outline=outline,
                edge=edge,
                cap=cap,
            )
        )

    # --- overlay marks (3D scene) -------------------------------------------

    def write(
        self,
        x: float,
        baseline: float,
        text: str,
        face: Face,
        color: RGBA | None = None,
        align: str = "left",
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        shadow: Shadow | None = None,
    ) -> float:
        """Text in ``face`` with its baseline at ``baseline``; returns its width.

        ``outline`` 0 draws no outline; ``shadow`` puts a soft shadow under it.
        """
        width = face.width(text)
        if align == "center":
            x -= width / 2
        elif align == "right":
            x -= width
        blob = face.blob(text)
        if blob is not None:
            self._prims.append(
                _Prim(
                    "text", None, color or self.style.primary, 0.0, None, self._clip, blob=blob,
                    pos=(x, baseline), outline=outline, edge=edge,
                    shadow=shadow if shadow is not None or outline != 0.0 else self.plain_shadow,
                )
            )  # fmt: skip
        return width

    def rect(
        self,
        rect: Rect,
        color: RGBA | None = None,
        width: float | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
    ) -> None:
        """An unfilled rectangle (x0, y0, x1, y1) with square corners."""
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        self._stroke(path, color, width, None, outline=outline, edge=edge, cap="square")

    def solid(
        self,
        path: skia.Path,
        color: RGBA,
        *,
        outline: float | None = 0.0,
        edge: RGBA | None = None,
    ) -> None:
        """A filled path in the colour pass; with ``outline`` > 0 an edge around it."""
        self._prims.append(
            _Prim("solid", path, color, 0.0, None, self._clip, outline=outline, edge=edge)
        )

    def fill_rect(
        self, rect: Rect, color: RGBA, *, outline: float | None = 0.0, edge: RGBA | None = None
    ) -> None:
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        self.solid(path, color, outline=outline, edge=edge)

    def dot(
        self,
        center: Point,
        radius: float,
        color: RGBA,
        *,
        outline: float | None = 0.0,
        edge: RGBA | None = None,
    ) -> None:
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self.solid(path, color, outline=outline, edge=edge)

    def plate(
        self, rect: Rect, color: RGBA, glass: Glass | None = None, scale: float = 1.0
    ) -> None:
        """A plate behind a group of marks: flat and translucent with square
        corners, or frosted ``glass`` (its lengths times ``scale``)."""
        if glass is None:
            self.backing(rect, color)
            return
        k = scale
        g = Glass(glass.tint, glass.radius * k, glass.blur * k, glass.sheen, glass.rim * k,
                  glass.rim_top, glass.rim_bottom, glass.tab_sheen, glass.saturation)  # fmt: skip
        self._prims.append(
            _Prim(
                "glass",
                _rounded(rect, g.radius),
                g.tint,
                0.0,
                None,
                self._clip,
                outlined=False,
                glass=g,
                rect=tuple(rect),
            )
        )

    def picture(self, rect: Rect, image: np.ndarray, radius: float = 0.0) -> None:
        """An RGBA picture ((H, W, 4) uint8) drawn into ``rect`` now, over
        what is queued, with its corners rounded by ``radius``."""
        self.flush()
        c = self.canvas
        c.save()
        _clip_rounded(c, rect, radius)
        img = skia.Image.fromarray(np.ascontiguousarray(image), colorType=skia.kRGBA_8888_ColorType)
        paint = skia.Paint()
        paint.setAlphaf(self._opacity)
        sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone)
        c.drawImageRect(img, skia.Rect.MakeLTRB(*rect), sampling, paint)
        c.restore()

    @contextmanager
    def window(self, rect: Rect, radius: float = 0.0) -> Iterator[skia.Canvas]:
        """Draw inside ``rect``, clipped to it (corners rounded by ``radius``)
        with its top left corner as the origin: for a whole HUD drawn into a
        small picture with its own ``Pen``. Gives the canvas."""
        self.flush()
        c = self.canvas
        c.save()
        _clip_rounded(c, rect, radius)
        c.translate(rect[0], rect[1])
        try:
            yield c
        finally:
            c.restore()

    def rim(self, rect: Rect, glass: Glass, scale: float = 1.0) -> None:
        """The rim of a glass plate alone (round a picture), now."""
        self.flush()
        _draw_rim(self.canvas, rect, glass.radius * scale, glass.rim * scale, glass.rim_top,
                  glass.rim_bottom, self._opacity)  # fmt: skip

    def tab(self, rect: Rect, color: RGBA, plate: Rect, glass: Glass | None = None,
            scale: float = 1.0) -> None:  # fmt: skip
        """A coloured tab inside a plate: square on a flat plate; on glass,
        cut to the plate's rounded corners, with a soft light from the top."""
        if glass is None:
            self.fill_rect(rect, color)
            return
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        path = skia.Op(path, _rounded(plate, glass.radius * scale), skia.PathOp.kIntersect_PathOp)
        self.solid(path, color, outline=0.0)
        if glass.tab_sheen > 0:
            self._prims.append(
                _Prim(
                    "sheen",
                    path,
                    (255, 255, 255, round(255 * glass.tab_sheen)),
                    0.0,
                    None,
                    self._clip,
                    outlined=False,
                    rect=tuple(rect),
                )
            )

    def wash(self, rect: Rect, color: RGBA, plate: Rect, radius: float, toward: str) -> None:
        """A wash of ``color`` over one end of a plate: full at the edge of
        ``rect`` away from ``toward`` ("left" or "right") and fading to
        nothing at the other, cut to the ``plate``'s corners of ``radius``:
        glass stained at its end."""
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        path = skia.Op(path, _rounded(plate, radius), skia.PathOp.kIntersect_PathOp)
        x0, x1 = (rect[2], rect[0]) if toward == "left" else (rect[0], rect[2])
        self._prims.append(
            _Prim("wash", path, color, 0.0, None, self._clip, outlined=False, pos=(x0, x1))
        )

    # --- output -----------------------------------------------------------

    def flush(self) -> None:
        prims, self._prims = self._prims, []
        if not prims:
            return
        # Glass first, straight on the canvas: inside a layer its blur would
        # see the empty layer, not the picture.
        for p in prims:
            if p.kind == "glass":
                with _clipped(self.canvas, p.clip):
                    _draw_glass(self.canvas, p, self._opacity)
        prims = [p for p in prims if p.kind != "glass"]
        if not prims:
            return
        if self._opacity < 1.0:
            self.canvas.saveLayerAlpha(None, round(255 * self._opacity))
            try:
                self._flush(prims)
            finally:
                self.canvas.restore()
            return
        self._flush(prims)

    def _flush(self, prims: list[_Prim]) -> None:
        s = self.style
        canvas = self.canvas
        for p in prims:  # backings and pictures first, under everything of this group
            if p.kind == "backing":
                with _clipped(canvas, p.clip):
                    canvas.drawPath(p.path, _fill_paint(p.color))
            elif p.kind == "image":
                with _clipped(canvas, p.clip):
                    canvas.save()
                    canvas.concat(p.matrix)
                    sampling = skia.SamplingOptions(
                        skia.FilterMode.kLinear, skia.MipmapMode.kLinear
                    )
                    canvas.drawImage(p.image, 0, 0, sampling, skia.Paint(Alphaf=p.color[3] / 255))
                    canvas.restore()
        for p in prims:  # outlines (and shadows)
            if not p.outlined:
                continue
            ow = s.outline_width if p.outline is None else p.outline
            edge = s.outline if p.edge is None else p.edge
            with _clipped(canvas, p.clip):
                if p.shadow is not None and p.kind == "text":
                    paint = _fill_paint(p.shadow.color)
                    paint.setMaskFilter(
                        skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, p.shadow.sigma)
                    )
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], paint)
                if ow <= 0:
                    if p.kind == "fill" and p.fill is not None:
                        canvas.drawPath(p.path, _fill_paint(p.fill))
                    continue
                if p.kind == "text":
                    paint = _stroke_paint(edge, 2 * ow, None)
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], paint)
                elif p.kind == "fill":
                    canvas.drawPath(p.path, _stroke_paint(edge, p.width + 2 * ow, None))
                    if p.fill is not None:
                        canvas.drawPath(p.path, _fill_paint(p.fill))
                elif p.kind == "solid":
                    paint = _stroke_paint(edge, 2 * ow, None)
                    paint.setStrokeJoin(skia.Paint.kMiter_Join)
                    canvas.drawPath(p.path, paint)
                else:
                    canvas.drawPath(p.path, _stroke_paint(edge, p.width + 2 * ow, p.dash, p.cap))
        for p in prims:  # colours
            if p.kind in ("backing", "image"):
                continue
            with _clipped(canvas, p.clip):
                if p.kind == "sheen":
                    y0, y1 = p.rect[1], p.rect[1] + (p.rect[3] - p.rect[1]) * 0.6
                    shader = skia.GradientShader.MakeLinear(
                        [skia.Point(0, y0), skia.Point(0, y1)],
                        [_color(p.color), _color((*p.color[:3], 0))],
                    )
                    canvas.drawPath(p.path, skia.Paint(Shader=shader, AntiAlias=True))
                elif p.kind == "wash":
                    shader = skia.GradientShader.MakeLinear(
                        [skia.Point(p.pos[0], 0), skia.Point(p.pos[1], 0)],
                        [_color(p.color), _color((*p.color[:3], 0))],
                    )
                    canvas.drawPath(p.path, skia.Paint(Shader=shader, AntiAlias=True))
                elif p.kind == "text":
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], _fill_paint(p.color))
                elif p.kind == "solid":
                    canvas.drawPath(p.path, _fill_paint(p.color))
                else:
                    canvas.drawPath(p.path, _stroke_paint(p.color, p.width, p.dash, p.cap))


@contextmanager
def _clipped(canvas: skia.Canvas, clip: skia.Rect | skia.Path | None) -> Iterator[None]:
    if clip is None:
        yield
        return
    canvas.save()
    if isinstance(clip, skia.Path):
        canvas.clipPath(clip, doAntiAlias=True)
    else:
        canvas.clipRect(clip, doAntiAlias=True)
    try:
        yield
    finally:
        canvas.restore()


def _rounded(rect: Rect, radius: float) -> skia.Path:
    path = skia.Path()
    path.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(*rect), radius, radius))
    return path


def _draw_glass(canvas: skia.Canvas, p: _Prim, opacity: float) -> None:
    """Frosted glass in ``p.path``: the canvas under it blurred and tinted,
    a light from the top, then the rim; all at ``opacity``."""
    g = p.glass
    x0, y0, x1, y1 = p.rect
    r = skia.Rect.MakeLTRB(x0, y0, x1, y1)
    paint = skia.Paint()
    paint.setAlphaf(opacity)
    blur = skia.ImageFilters.Blur(g.blur, g.blur)
    if g.saturation != 1.0:  # richer colour under the glass, as a vibrant material has
        s = g.saturation
        lr, lg, lb = 0.2126 * (1 - s), 0.7152 * (1 - s), 0.0722 * (1 - s)
        matrix = [lr + s, lg, lb, 0, 0, lr, lg + s, lb, 0, 0, lr, lg, lb + s, 0, 0, 0, 0, 0, 1, 0]
        blur = skia.ImageFilters.ColorFilter(skia.ColorFilters.Matrix(matrix), blur)
    record = skia.Canvas.SaveLayerRec(r, paint, blur, 0)  # kept alive while the layer is open
    canvas.save()
    canvas.clipPath(p.path, doAntiAlias=True)
    canvas.saveLayer(record)
    canvas.drawRect(r, _fill_paint(g.tint))
    if g.sheen > 0:
        shader = skia.GradientShader.MakeLinear(
            [skia.Point(0, y0), skia.Point(0, y1)],
            [skia.Color4f(1, 1, 1, g.sheen), skia.Color4f(1, 1, 1, 0.0)],
        )
        canvas.drawRect(r, skia.Paint(Shader=shader))
    canvas.restore()
    canvas.restore()
    if g.rim > 0:
        _draw_rim(canvas, p.rect, g.radius, g.rim, g.rim_top, g.rim_bottom, opacity)


def _draw_rim(canvas: skia.Canvas, rect: Rect, radius: float, width: float, top: float,
              bottom: float, opacity: float) -> None:  # fmt: skip
    """A rounded rim ``width`` wide just inside ``rect``, white at ``top``
    alpha at the top edge fading to ``bottom`` at the bottom edge."""
    x0, y0, x1, y1 = rect
    inner = skia.Rect.MakeLTRB(x0, y0, x1, y1).makeInset(width / 2, width / 2)
    r = max(0.0, radius - width / 2)
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(0, y0), skia.Point(0, y1)],
        [skia.Color4f(1, 1, 1, top * opacity), skia.Color4f(1, 1, 1, bottom * opacity)],
    )
    paint = skia.Paint(Shader=shader, Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                       AntiAlias=True)  # fmt: skip
    canvas.drawRRect(skia.RRect.MakeRectXY(inner, r, r), paint)


def _clip_rounded(canvas: skia.Canvas, rect: Rect, radius: float) -> None:
    if radius > 0:
        canvas.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(*rect), radius, radius),
                         doAntiAlias=True)  # fmt: skip
    else:
        canvas.clipRect(skia.Rect.MakeLTRB(*rect), doAntiAlias=True)


def _fill_paint(color: RGBA) -> skia.Paint:
    return skia.Paint(Color=_color(color), AntiAlias=True, Style=skia.Paint.kFill_Style)


def _stroke_paint(
    color: RGBA, width: float, dash: tuple[float, float] | None, cap: str = "round"
) -> skia.Paint:
    paint = skia.Paint(
        Color=_color(color),
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=_CAPS[cap],
        StrokeJoin=skia.Paint.kRound_Join if cap == "round" else skia.Paint.kMiter_Join,
    )
    if dash is not None:
        paint.setPathEffect(skia.DashPathEffect.Make(list(dash), 0.0))
    return paint


def rotate(points: np.ndarray, angle: float, origin: Point) -> np.ndarray:
    """Rotate points (n, 2) by ``angle`` radians clockwise on screen about ``origin``."""
    c, s = np.cos(angle), np.sin(angle)
    p = np.asarray(points, float) - origin
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], axis=1) + origin


class Layer:
    """A transparent layer over part of a frame, with its own ``Pen``.

    Marks drawn on it (in frame pixels) can be cut away where a coverage mask
    of the whole frame is opaque (the 2D trails pass under the aircraft that
    way) before the layer is laid over the frame. ``box`` (x0, y0, x1, y1)
    limits the layer to the part of the frame the marks can reach: work on a
    layer costs in proportion to its area.

    A layer is made once for a frame size and used again for every frame:
    ``reset`` empties it and sets the next frame's box (making the pixels
    of a full frame costs more than drawing the marks).
    """

    def __init__(
        self, width: int, height: int, style: Style, box: tuple[int, int, int, int] | None = None
    ) -> None:
        self.width, self.height = int(width), int(height)
        # premultiplied BGRA, a raster surface's own layout: laid over a frame,
        # it blends to the same values as a surface skia makes itself
        self.pixels = np.zeros((self.height, self.width, 4), np.uint8)
        self._words = self.pixels.view(np.uint32)[..., 0]  # one per pixel: quicker to clear
        self.surface = skia.Surface(
            self.pixels, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType
        )
        self.pen = Pen(self.surface.getCanvas(), style)
        self.x0 = self.y0 = self.x1 = self.y1 = 0
        self.empty = True
        self.reset(box)

    def reset(self, box: tuple[int, int, int, int] | None = None) -> None:
        """Empty the layer (marks not yet drawn are dropped) and limit it to ``box``."""
        self.pen._prims = []
        if not self.empty:
            self._words[self.y0 : self.y1, self.x0 : self.x1] = 0
        x0, y0, x1, y1 = box if box is not None else (0, 0, self.width, self.height)
        self.x0, self.y0 = max(0, int(x0)), max(0, int(y0))
        self.x1, self.y1 = min(self.width, int(x1)), min(self.height, int(y1))
        self.empty = self.x1 <= self.x0 or self.y1 <= self.y0
        canvas = self.pen.canvas
        canvas.restoreToCount(1)
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(self.x0, self.y0, self.x1, self.y1))

    def cut(self, coverage: np.ndarray) -> None:
        """Clear the layer where ``coverage`` (frame H, W) uint8 is opaque, in proportion."""
        self.pen.flush()
        if self.empty:
            return
        part = coverage[self.y0 : self.y1, self.x0 : self.x1]
        rows = np.flatnonzero(part.any(axis=1))
        if not len(rows):
            return
        cols = np.flatnonzero(part[rows[0] : rows[-1] + 1].any(axis=0))
        # only where the mask is: drawing it costs in proportion to its area
        y0, y1 = self.y0 + int(rows[0]), self.y0 + int(rows[-1]) + 1
        x0, x1 = self.x0 + int(cols[0]), self.x0 + int(cols[-1]) + 1
        mask = np.ascontiguousarray(coverage[y0:y1, x0:x1])
        image = skia.Image.fromarray(mask, colorType=skia.kAlpha_8_ColorType)
        paint = skia.Paint(BlendMode=skia.BlendMode.kDstOut)
        self.pen.canvas.drawImage(image, x0, y0, skia.SamplingOptions(), paint)

    def cut_rects(self, rects) -> None:
        """Clear the layer inside rectangles (x0, y0, x1, y1), anti-aliased."""
        self.pen.flush()
        paint = skia.Paint(BlendMode=skia.BlendMode.kClear, AntiAlias=True)
        for r in rects:
            self.pen.canvas.drawRect(skia.Rect.MakeLTRB(*r), paint)

    def draw_onto(self, canvas: skia.Canvas) -> None:
        self.pen.flush()
        if self.empty:
            return
        image = skia.Image.fromarray(
            self.pixels, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType,
            copy=False,
        )  # fmt: skip
        box = skia.Rect.MakeLTRB(self.x0, self.y0, self.x1, self.y1)
        canvas.drawImageRect(image, box, box, skia.SamplingOptions())
