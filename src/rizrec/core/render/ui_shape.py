"""Bake padded coverage masks for soft-edged HUD shapes."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .assets import Texture

_SS = 4


class ShapeTexture(Texture):
    __slots__ = ("_inner_size",)

    def __init__(self, ctx, name: str, width: int, height: int, radius: float,
                 feather: float, stroke: float | None = None):
        self._inner_size = (width, height)
        super().__init__(ctx, _soft_shape(width, height, radius, feather, stroke), name)

    def padded_size(self, width: float, height: float) -> tuple[float, float]:
        """Include the transparent border in the quad without enlarging the shape."""
        w, h = self._inner_size
        return width * self.width / w, height * self.height / h


def _soft_shape(width: int, height: int, radius: float, feather: float,
                stroke: float | None) -> Image.Image:
    # Leave a zero-alpha texel beyond the feather for GL's linear sampling.
    pad = math.ceil(feather) + 1
    w, h = width + 2 * pad, height + 2 * pad
    x = np.abs((np.arange(w * _SS, dtype=np.float32) + .5) / _SS - w / 2)
    y = np.abs((np.arange(h * _SS, dtype=np.float32) + .5) / _SS - h / 2)
    corner_x = x[None, :] - (width / 2 - radius)
    corner_y = y[:, None] - (height / 2 - radius)
    d = np.hypot(np.maximum(corner_x, 0), np.maximum(corner_y, 0))
    d += np.minimum(np.maximum(corner_x, corner_y), 0) - radius
    if stroke is not None:
        d = np.maximum(d, -d - stroke)
    alpha = np.clip(.5 - d / (2 * feather), 0.0, 1.0)
    mask = Image.fromarray(np.rint(alpha * 255).astype('uint8')).resize((w, h), Image.BOX)
    img = Image.new('RGBA', (w, h), (255, 255, 255, 255))
    img.putalpha(mask)
    return img
