"""Play's All Perfect overlay, timed from the same LevelOver as the white card."""

from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFont

from . import watch
from .assets import AssetStore, Texture

_BADGE_START = 1.04
_BADGE_END = 1.45
_RING_START = 1.49
_RING_DURATION = 0.96
_OUTER_DOTS_START = 1.53
_INNER_DOTS_START = 1.58
_DOTS_END = 2.34
_DOTS_FRAMES = 50  # The first two frames are transparent.
_BURST_D = 1400.0
_GOLD = (1.0, 193 / 255, 0.0)
_DOTS_GOLD = (1.0, 216 / 255, 95 / 255)
_WHITE = (1.0, 1.0, 1.0)
_LABEL_SS = 3
_LABEL_PAD_Y = 12

# Weighted Unity curve handles from the Android AP TweenInfo components.
_BADGE_EASE = (.996627331, .996627331 * .00558469770,
               1 - .337268114, 1 - .337268114 * 1.00116909)
# The lettering grows slowly after the burst, then continues growing into the reveal.
_TEXT_SCALE = ((1.45, 1.00), (1.80, 1.10), (2.38, 1.133), (2.74, 1.145),
               (3.12, 1.145), (3.45, 1.159), (3.75, 1.191), (3.93, 1.214), (4.07, 1.215))
_REVEAL_EASE = (.82, .025, .65, .925)
_RING_SIZE_EASE = (.00168634066, .00168634066 * 206.834854, 0.0, 1 - .00181258051)
_RING_WIDTH_EASE = (.00168634066, .00168634066 * 297.050049, 0.0, 1 - .00181258051)


def _text_scale(elapsed: float) -> float:
    for (a, v0), (b, v1) in zip(_TEXT_SCALE, _TEXT_SCALE[1:]):
        if elapsed < b:
            u = max(0.0, (elapsed - a) / (b - a))
            return v0 + (v1 - v0) * u
    return _TEXT_SCALE[-1][1]


class AllPerfect:
    def __init__(self, assets: AssetStore):
        self.assets = assets
        self._dots: tuple[Texture, ...] = ()
        self._label: Texture | None = None

    def prewarm(self) -> None:
        if self._label is not None:
            return
        # PE's Halftone textures are bilinear with no mip levels; retain the small inner dots.
        self._dots = tuple(self.assets.get(f"Halftone/Halftone_{i:02}", mipmaps=False)
                           for i in range(3, _DOTS_FRAMES + 1))
        self._label = self._label_texture()

    def release(self) -> None:
        if self._label is not None:
            self._label.gl.release()
            self._label = None
        self._dots = ()

    def _label_texture(self) -> Texture:
        ss = _LABEL_SS
        path = os.path.join(self.assets.root, "fonts", "hybrid.ttf")
        rgba = Image.new("RGBA", (300 * ss, (160 + 2 * _LABEL_PAD_Y) * ss))
        # Calibrate visible ink against Pastel Lines, keeping the native Hybrid face and mspace.
        for word, size, cy, mspace, dilate, edge in (
            ("ALL", 86, 34, 0.0, 3.0, 3.0),
            ("PERFECT", 54, 123, .7, 2.1, 2.3),
        ):
            font = ImageFont.truetype(path, size * ss)
            face = round(dilate * ss)
            outline = face + round(edge * ss)
            row = Image.new("RGBA", (rgba.width, 100 * ss))
            draw = ImageDraw.Draw(row)
            cells = ((word, row.width / 2),) if not mspace else tuple(
                (ch, row.width / 2 + (i - (len(word) - 1) / 2) * size * ss * mspace)
                for i, ch in enumerate(word)
            )
            for stroke, color in ((outline, (173, 148, 72, 255)), (face, (255, 255, 255, 255))):
                for text, cx in cells:
                    x0, y0, x1, y1 = font.getbbox(text)
                    draw.text((cx - (x0 + x1) / 2, (row.height - y0 - y1) / 2),
                              text, font=font, fill=color, stroke_width=stroke)
            rgba.alpha_composite(row, (0, round((cy + _LABEL_PAD_Y) * ss - row.height / 2)))
        return Texture(self.assets.ctx, rgba, "ap-label", mipmaps=True)

    def draw(self, card: watch.CardBatch, white_card: watch.WatchCard, elapsed: float,
             accent: tuple[int, int, int], cover_path: str) -> None:
        elapsed = round(elapsed, 9)  # Subtraction on long tracks must not miss a frame boundary.
        if elapsed <= _BADGE_START or elapsed >= watch.AP_OUTRO_TOTAL:
            return
        self.prewarm()
        assert self._label is not None
        x, y, s = white_card.cx, white_card.cy, white_card.scale
        ring_t = elapsed - _RING_START
        badge_in = watch.bezier((elapsed - _BADGE_START) / (_BADGE_END - _BADGE_START), *_BADGE_EASE)
        badge_scale = 2.0 - badge_in
        diameter = watch.ART_D * s * badge_scale

        def center(tex: Texture, w: float, h: float, rgb, alpha: float = 1.0, **kwargs) -> None:
            card.quad(tex, x - w / 2, y - h / 2, x + w / 2, y + h / 2, (*rgb, alpha), **kwargs)

        def dots_at(start: float) -> Texture | None:
            if not start <= elapsed < _DOTS_END:
                return None
            index = math.floor(len(self._dots) * (elapsed - start) / (_DOTS_END - start))
            return self._dots[min(index, len(self._dots) - 1)]

        outer = dots_at(_OUTER_DOTS_START)
        if outer is not None:
            center(outer, _BURST_D * s, _BURST_D * s, _DOTS_GOLD, .8)
        disc_clip = (x, y, diameter / 2, 0.0)
        center(self.assets.white, diameter + 2, diameter + 2, _GOLD, badge_in, clip=disc_clip)
        inner = dots_at(_INNER_DOTS_START)
        if inner is not None:
            center(inner, diameter, diameter, _WHITE, .8 * badge_in, clip=disc_clip)
        text_scale = s * badge_scale * _text_scale(elapsed)
        center(self._label, self._label.width * text_scale / _LABEL_SS,
               self._label.height * text_scale / _LABEL_SS, _WHITE, badge_in)

        if 0.0 <= ring_t < _RING_DURATION:
            t = ring_t / _RING_DURATION
            r = (400.0 + 1000.0 * watch.bezier(t, *_RING_SIZE_EASE)) * s / 2
            stroke = 16.0 * (1.0 - watch.bezier(t, *_RING_WIDTH_EASE)) * s
            center(self.assets.white, 2 * r + 2, 2 * r + 2, _GOLD, clip=(x, y, r, r - stroke))
        if elapsed > watch.AP_REVEAL_START:
            p = watch.bezier((elapsed - watch.AP_REVEAL_START) / watch.AP_REVEAL_DURATION, *_REVEAL_EASE)
            radius = watch.ART_D * s * p / 2
            if radius > 0.0:
                badge = white_card.badge_texture(accent, cover_path)
                center(badge, watch.RIM_D * s, watch.RIM_D * s, _WHITE, clip=(x, y, radius, 0.0))
