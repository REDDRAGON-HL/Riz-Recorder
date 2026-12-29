"""In-game (non-auto) HUD: life bar, star row and combo.

The layout comes from the PC prefab (``sharedassets8``) and was checked
against the desktop/device recordings added on 2026-11-25:

* a capsule life bar across the top (white body + theme fill + pale empty part);
* five hollow dots at the top-left (the performance-rating display);
* ``combo N`` at the top-right, right aligned at the combo canvas edge —
  lowercase label plus the **weighted** combo (C / 2C-5 / 3C-13 / 4C-24).

A recording renders a perfect play, so the run simply counts the judgements
that have already happened.  Every note is one judgement at ``start_sec``;
a hold is **two** — one at the head and one when the body ends
(``end_sec``), matching the game.  Accuracy follows the game's own formula
(``NormalModeInLevelController.GetJudge``):
``comboScore(passed)/comboScore(total) + 0.2 * passed/total`` in 0..1.2.
"""

from __future__ import annotations

import bisect
import os

from PIL import Image, ImageDraw, ImageFont

from ..chart.chart import Chart, NOTE_HOLD
from .assets import AssetStore, Texture
from .ui_shape import ShapeTexture
from .watch import bezier

# design-space layout (1080x1920), from the PC prefab (sharedassets8) and the
# device recording: LifeBar rect 968x38 at y 82; white body inset 2.5 and
# theme fill / pale cover inset 6.0 (white border 3.5px, shadow ring 2.5px);
# the bar is a capsule.  Star rings are LeanCircle size 45.504 / thickness 5.
BAR_X = 56.0
BAR_Y = 82.0
BAR_W = 968.0
BAR_H = 38.0
BAR_RADIUS = 19.0
BAR_BODY_INSET = 2.5      # white body; leaves a ~2.5px shadow ring
BAR_ACCENT_INSET = 6.0    # theme fill / pale cover; white border 3.5px
BAR_COVER_ALPHA = 0.82

STAR_FIRST_X = 86.0      # first rating dot centre (prefab + recording)
STAR_DX = 58.46
STAR_CY = 174.0
STAR_D = 45.504          # LeanCircle rect size = outer diameter
STAR_STROKE = 5.0        # prefab LeanCircle thickness
STAR_FEATHER = 0.8
STAR_FILL_D = 27.018
STAR_ALPHA = 61 / 255    # empty ring: #242424 at 23.9%
STAR_INK = (36, 36, 36)  # 0.14 grey
COMBO_RIGHT = 1019.0
COMBO_BASELINE = 203.0
COMBO_NUMBER = 62.0
COMBO_LABEL = 43.0
COMBO_LABEL_TEXT = "combo "
COMBO_TRACKING = 3.1 / 100.0
COMBO_SPACE_CORRECTION = 4.0

TEXT_FACE = (73, 73, 73)  # TMP m_fontColor 0.286
TEXT_STROKE = (255, 255, 255)
# Match the effective TMP face and white border in same-size PE screenshots.
OUTLINE_RATIO = 0.058
DILATE_RATIO = 0.020
GLYPHS = "0123456789.%abcdefghijklmnopqrstuvwxyz "

# top-centre "pull down to pause" handle: HintBar 45x6 at y=130 (black 20%)
HINT_W = 45.0
HINT_H = 6.0
HINT_Y = 130.0
HINT_ALPHA = 0.20
HINT_TEXT = "向下滑动以暂停"
# Android PauseHint #2226. Keys store (time, value, in slope, out slope,
# in weight, out weight); the popup moves the LifeBar, not the entire HUD.
_LIFE_DIP = (
    (0.0, 0.0, 3.22830677, 3.22830677, 0.0, 0.3255319),
    (1/3, 1.0, 0.00271636, 0.0, 1.0, 0.03138297),
    (1.0, 0.0, -0.00189378, -0.00189378, 0.49787238, 0.0),
)
_HINT_MOVE = (
    (0.0, 0.0, 0.95122039, 0.95122039, 0.0, 0.31914893),
    (1/3, 1.0, 0.00222196, 0.00416845, 0.79574472, 0.13812828),
    (1.0, 0.403, -0.00448196, -0.00448196, 0.77888691, 0.0),
)
_HINT_GROW = (0.39787233, 0.0006285739, 0.0021276474, 1.0)


def _unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def _hint_curve(keys, t: float) -> float:
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            dt, dy = b[0] - a[0], b[1] - a[1]
            p = bezier((t - a[0]) / dt, a[5], a[3] * a[5] * dt / dy,
                       1.0 - b[4], 1.0 - b[2] * b[4] * dt / dy)
            return a[1] + dy * p
    return keys[-1][1]


def pause_hint_state(elapsed: float) -> tuple[float, float, float, float, float]:
    """Return (life-bar dip, hint Y, root scale, handle alpha, text alpha)."""
    if elapsed < 0.0 or elapsed >= 1.7:
        return 0.0, HINT_Y, 1.0, 1.0, 0.0
    if elapsed >= 1.5:
        p = _unit((elapsed - 1.5) / 0.2)
        return 0.0, HINT_Y + 70.0 * 0.403 * (1.0 - p)**4, 1.0 + 4.0 * (1.0 - p)**3, p, 1.0 - p
    fade = _unit(elapsed / 0.2)
    dip = 9.0 * _hint_curve(_LIFE_DIP, elapsed / 0.75)
    y = HINT_Y + 70.0 * _hint_curve(_HINT_MOVE, elapsed / 0.75)
    scale = 1.0 + 4.0 * bezier(elapsed / 0.5, *_HINT_GROW)
    return dip, y, scale, 1.0 - fade, fade



def combo_score(count: int) -> int:
    """Weighted combo used by the accuracy formula (wiki)."""
    if count <= 5:
        return count
    if count <= 8:
        return 2 * count - 5
    if count <= 11:
        return 3 * count - 13
    return 4 * count - 24


def judge_times(chart: Chart) -> list[float]:
    """Sorted times of every judgement the game counts toward combo.

    Tap / drag: one judgement at the note time.  Hold: two — the head at
    ``start_sec`` and the tail at ``end_sec`` — so a chart's combo range is
    ``notes + holds``, not ``notes``.
    """
    times: list[float] = []
    for note in chart.notes:
        times.append(note.start_sec)
        if note.kind == NOTE_HOLD:
            times.append(note.end_sec)
    times.sort()
    return times


class _GlyphAtlas:
    __slots__ = ("tex", "cells")

    def __init__(self, tex: Texture, cells: dict):
        self.tex = tex
        self.cells = cells


class Hud:
    def __init__(self, assets: AssetStore, width: int, height: int):
        self.assets = assets
        self.width = int(width)
        self.height = int(height)
        self._judge_times: list[float] = []
        self._total_judges = 0
        self._total_combo = 0
        self._prepared = None
        self._bar: Texture | None = None
        self._fill: Texture | None = None
        self._bar_key = None
        self._rating_shapes: tuple[ShapeTexture, ShapeTexture] | None = None
        self._hint: ShapeTexture | None = None
        self._hint_label_tex: Texture | None = None
        self._hint_label_key = None
        self._hint_label_size = (0.0, 0.0)
        self._glyphs: dict[int, _GlyphAtlas] = {}

    @property
    def scale(self) -> float:
        return self.width / 1080.0

    def resize(self, width: int, height: int) -> None:
        if (width, height) == (self.width, self.height):
            return
        self.width, self.height = int(width), int(height)
        self._bar = None
        self._fill = None
        self._bar_key = None
        if self._rating_shapes is not None:
            for tex in self._rating_shapes:
                tex.gl.release()
        self._rating_shapes = None
        if self._hint is not None:
            self._hint.gl.release()
        self._hint = None
        self._hint_label_tex = None
        self._hint_label_key = None
        self._hint_label_size = (0.0, 0.0)
        self._glyphs = {}

    # -- data ------------------------------------------------------------

    def prepare(self, chart: Chart) -> None:
        if chart is self._prepared:
            return
        self._prepared = chart
        self._judge_times = judge_times(chart)
        self._total_judges = len(self._judge_times)
        self._total_combo = combo_score(self._total_judges)

    def combo_at(self, time_sec: float) -> int:
        """Displayed combo is the wiki's weighted value, not the raw count."""
        raw = bisect.bisect_right(self._judge_times, time_sec + 1e-6)
        return combo_score(raw)

    def accuracy_at(self, time_sec: float) -> float:
        """Live accuracy (percentage) of a perfect play.

        Reverse engineered from ``NormalModeInLevelController.GetJudge``
        (PC GameAssembly 0x3C0641..0x3C06A7):

            nowNotePercent  = _comboScore / _maxComboScore
            challengePercent = hitNotes / _allComboNum
            _nowPercent = (nowNotePercent + 0.2 * challengePercent)
                          * _completeRateScale

        ``_completeRateScale`` is 1 for normal play.  The star row needs
        ``_nowPercent`` in 0..1.2, so this returns 0..120.
        """
        if self._total_combo <= 0:
            return 100.0
        passed = bisect.bisect_right(self._judge_times, time_sec + 1e-6)
        note_ratio = combo_score(passed) / self._total_combo
        hit_ratio = passed / self._total_judges
        return 100.0 * (note_ratio + 0.2 * hit_ratio)

    # -- textures --------------------------------------------------------

    def prewarm(self, chart: Chart, accent: tuple[int, int, int]) -> None:
        """Bake every HUD texture once so the entrance has no first-frame hitch."""
        self.prepare(chart)
        self._bar_textures(accent)
        self._rating_textures()
        self._hint_texture()
        self._hint_label()
        s = self.scale
        self._glyph_atlas(max(4, int(round(COMBO_NUMBER * s))))
        self._glyph_atlas(max(4, int(round(COMBO_LABEL * s))))

    def _bar_textures(self, accent: tuple[int, int, int]) -> tuple[Texture, Texture]:
        """Baked life bar layers (prefab: Shadow/Border/BGColor/BGCover/Fill).

        ``base`` holds the capsule shadow, the white body and the pale (82%
        white over accent) empty track; ``fill`` is the accent capsule and is
        drawn on top, cropped horizontally by the life fraction.
        """
        s = self.scale
        px_w = max(8, round(BAR_W * s))
        px_h = max(4, round(BAR_H * s))
        key = (accent, px_w, px_h)
        if self._bar is not None and self._fill is not None and self._bar_key == key:
            return self._bar, self._fill
        ss = 2
        n_w, n_h = px_w * ss, px_h * ss

        def box(inset: float):
            return (
                inset * s * ss,
                inset * s * ss,
                n_w - 1 - inset * s * ss,
                n_h - 1 - inset * s * ss,
            )

        img = Image.new("RGBA", (n_w, n_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(box(0), radius=BAR_RADIUS * s * ss,
                               fill=(0, 0, 0, 51))
        draw.rounded_rectangle(box(BAR_BODY_INSET), radius=(BAR_RADIUS - BAR_BODY_INSET) * s * ss,
                               fill=(255, 255, 255, 255))
        draw.rounded_rectangle(box(BAR_ACCENT_INSET), radius=(BAR_RADIUS - BAR_ACCENT_INSET) * s * ss,
                               fill=(accent[0], accent[1], accent[2], 255))
        cover = Image.new("RGBA", (n_w, n_h), (0, 0, 0, 0))
        ImageDraw.Draw(cover).rounded_rectangle(
            box(BAR_ACCENT_INSET), radius=(BAR_RADIUS - BAR_ACCENT_INSET) * s * ss,
            fill=(255, 255, 255, round(255 * BAR_COVER_ALPHA)),
        )
        img = Image.alpha_composite(img, cover)
        img = img.resize((px_w, px_h), Image.LANCZOS)

        acc_w = max(2, round((BAR_W - 2 * BAR_ACCENT_INSET) * s))
        acc_h = max(2, round((BAR_H - 2 * BAR_ACCENT_INSET) * s))
        fill = Image.new("RGBA", (acc_w * ss, acc_h * ss), (0, 0, 0, 0))
        ImageDraw.Draw(fill).rounded_rectangle(
            (0, 0, acc_w * ss - 1, acc_h * ss - 1),
            radius=(BAR_RADIUS - BAR_ACCENT_INSET) * s * ss,
            fill=(accent[0], accent[1], accent[2], 255),
        )
        fill = fill.resize((acc_w, acc_h), Image.LANCZOS)

        for tex in (self._bar, self._fill):
            if tex is not None:
                try:
                    tex.gl.release()
                except Exception:
                    pass
        self._bar = Texture(self.assets.ctx, img, "hud-bar")
        self._fill = Texture(self.assets.ctx, fill, "hud-bar-fill")
        self._bar_key = key
        return self._bar, self._fill

    def _rating_textures(self) -> tuple[ShapeTexture, ShapeTexture]:
        if self._rating_shapes is None:
            s = self.scale
            ctx = self.assets.ctx
            ring = max(4, round(STAR_D * s))
            fill = max(2, round(STAR_FILL_D * s))
            rs, fs = ring / STAR_D, fill / STAR_FILL_D
            self._rating_shapes = (
                ShapeTexture(ctx, "hud-ring", ring, ring, ring / 2, STAR_FEATHER * rs, STAR_STROKE * rs),
                ShapeTexture(ctx, "hud-rating-fill", fill, fill, fill / 2, STAR_FEATHER * fs),
            )
        return self._rating_shapes

    def _hint_texture(self) -> ShapeTexture:
        """Top-centre pause handle: LeanBox 45x6, radius 50 (clamped), blur 0.2."""
        if self._hint is None:
            s = self.scale
            px_w = max(4, round(HINT_W * s))
            px_h = max(2, round(HINT_H * s))
            self._hint = ShapeTexture(self.assets.ctx, "hud-pause-hint", px_w, px_h,
                                      min(px_w, px_h) / 2, 0.2 * px_h / HINT_H)
        return self._hint

    def _hint_label(self) -> Texture:
        """Baked '向下滑动以暂停' (UI.Text ~30 design px, #242424)."""
        s = self.scale
        key = (self.width, self.height)
        if self._hint_label_tex is not None and self._hint_label_key == key:
            return self._hint_label_tex
        path = os.path.join(self.assets.root, "fonts", "hybrid_bold.ttf")
        font = ImageFont.truetype(path, max(8, round(30.0 * s)))
        bbox = font.getbbox(HINT_TEXT)
        w = max(1, bbox[2] - bbox[0])
        h = max(1, bbox[3] - bbox[1])
        img = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
        ImageDraw.Draw(img).text(
            (2 - bbox[0], 2 - bbox[1]), HINT_TEXT, font=font, fill=(36, 36, 36, 255)
        )
        if self._hint_label_tex is not None:
            try:
                self._hint_label_tex.gl.release()
            except Exception:
                pass
        self._hint_label_tex = Texture(self.assets.ctx, img, "hud-hint-text")
        self._hint_label_size = ((w + 4) / s, (h + 4) / s)
        self._hint_label_key = key
        return self._hint_label_tex

    def _glyph_atlas(self, px: int) -> _GlyphAtlas:
        cached = self._glyphs.get(px)
        if cached is not None:
            return cached
        font_path = os.path.join(self.assets.root, "fonts", "hybrid.ttf")
        ss = 4
        font = ImageFont.truetype(font_path, px * ss)
        dilate = round(px * ss * DILATE_RATIO)
        stroke = max(1, round(px * ss * OUTLINE_RATIO)) + dilate
        boxes = [font.getbbox(ch, anchor="ls", stroke_width=stroke) for ch in GLYPHS]
        cell_w = (max(x1 - x0 for x0, _, x1, _ in boxes) + ss - 1) // ss + 4
        cell_h = (max(y1 - y0 for _, y0, _, y1 in boxes) + ss - 1) // ss + 4
        width = cell_w * len(GLYPHS)
        img = Image.new("RGBA", (width, cell_h), (0, 0, 0, 0))
        out = {}
        for i, (ch, (x0, y0, x1, y1)) in enumerate(zip(GLYPHS, boxes)):
            adv = font.getlength(ch) / ss
            if ch == " ":
                out[ch] = (0.0, 0.0, 0.0, 0.0, 0, 0, adv, 0.0, 0.0)
                continue
            w, h = (x1 - x0 + ss - 1) // ss + 4, (y1 - y0 + ss - 1) // ss + 4
            tile = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
            draw = ImageDraw.Draw(tile)
            pos = (2 * ss - x0, 2 * ss - y0)
            for color, weight in ((TEXT_STROKE, stroke), (TEXT_FACE, dilate)):
                draw.text(pos, ch, font=font, anchor="ls", fill=(*color, 255),
                          stroke_width=weight, stroke_fill=(*color, 255))
            img.paste(tile.resize((w, h), Image.LANCZOS), (i * cell_w, 0))
            out[ch] = (i * cell_w / width, 0.0, (i * cell_w + w) / width,
                       h / cell_h, w, h, adv, x0 / ss - 2, y0 / ss - 2)
        tex = Texture(self.assets.ctx, img, f"hud-glyphs-{px}")
        atlas = _GlyphAtlas(tex, out)
        self._glyphs[px] = atlas
        return atlas

    # -- drawing ---------------------------------------------------------

    def draw(self, card, time_sec: float, accent: tuple[int, int, int],
             alpha: float = 1.0, life: float = 1.0, y_off: float = 0.0,
             hint_t: float = -1.0) -> None:
        s = self.scale
        oy = y_off * s
        bar_dip, hint_y, hint_scale, handle_alpha, text_alpha = pause_hint_state(hint_t)
        bar_y = oy + bar_dip * s
        base, fill = self._bar_textures(accent)
        card.quad(base, BAR_X * s, BAR_Y * s + bar_y, (BAR_X + BAR_W) * s,
                  (BAR_Y + BAR_H) * s + bar_y, (1.0, 1.0, 1.0, alpha))
        life = max(0.0, min(1.0, life))
        if life > 0.001:
            ax = BAR_X + BAR_ACCENT_INSET
            ay = BAR_Y + BAR_ACCENT_INSET
            aw = BAR_W - 2 * BAR_ACCENT_INSET
            ah = BAR_H - 2 * BAR_ACCENT_INSET
            card.quad(fill, ax * s, ay * s + bar_y, (ax + aw * life) * s,
                      (ay + ah) * s + bar_y, (1.0, 1.0, 1.0, alpha),
                      uv=(0.0, 0.0, life, 1.0))
        cx, cy = self.width / 2.0, hint_y * s + oy
        if handle_alpha > 0.0:
            hint = self._hint_texture()
            hw, hh = hint.padded_size(HINT_W * s * hint_scale, HINT_H * s * hint_scale)
            card.quad(hint, cx - hw / 2.0, cy - hh / 2.0, cx + hw / 2.0, cy + hh / 2.0,
                      (0.0, 0.0, 0.0, HINT_ALPHA * alpha * handle_alpha))
        if text_alpha > 0.001:
            tex = self._hint_label()
            tw, th = self._hint_label_size
            dw, dh = tw * s * hint_scale / 5.0, th * s * hint_scale / 5.0
            card.quad(tex, cx - dw / 2.0, cy - dh / 2.0, cx + dw / 2.0, cy + dh / 2.0,
                      (1.0, 1.0, 1.0, text_alpha * alpha))
        # Performance rating (表现评级): 60..120% in 10% steps, 7 dots total but
        # only 5 are shown until the 6th/7th (110%/120%) are reached.
        acc = self.accuracy_at(time_sec)
        # PE compares with a 0.001 percentage-point tolerance.
        lit = min(7, max(0, int((acc + 0.001 - 60.0) // 10.0) + 1))
        shown = max(5, lit)
        ring, disc = self._rating_textures()
        d, _ = ring.padded_size(STAR_D * s, STAR_D * s)
        fill_d, _ = disc.padded_size(STAR_FILL_D * s, STAR_FILL_D * s)
        ink = (STAR_INK[0] / 255.0, STAR_INK[1] / 255.0, STAR_INK[2] / 255.0)
        for i in range(shown):
            cx = (STAR_FIRST_X + i * STAR_DX) * s
            cy = STAR_CY * s + oy
            if i < 5:
                card.quad(ring, cx - d / 2.0, cy - d / 2.0, cx + d / 2.0, cy + d / 2.0,
                          (*ink, STAR_ALPHA * alpha))
            if i < lit:
                card.quad(ring, cx - d / 2.0, cy - d / 2.0, cx + d / 2.0, cy + d / 2.0,
                          (*ink, alpha))
                card.quad(disc, cx - fill_d / 2.0, cy - fill_d / 2.0,
                          cx + fill_d / 2.0, cy + fill_d / 2.0,
                          (accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0, alpha))
        # ``combo <n>`` is one right-aligned run: small label + gap + big number.
        # It is hidden until the first hit (combo 0).
        combo = self.combo_at(time_sec)
        if combo <= 0:
            return
        combo = str(combo)
        num_atlas = self._glyph_atlas(max(4, int(round(COMBO_NUMBER * s))))
        label_atlas = self._glyph_atlas(max(4, int(round(COMBO_LABEL * s))))
        num_spacing = COMBO_NUMBER * COMBO_TRACKING * s
        label_spacing = COMBO_LABEL * COMBO_TRACKING * s
        num_w = self._advance(num_atlas, combo, num_spacing) - num_spacing
        label_w = self._advance(label_atlas, COMBO_LABEL_TEXT, label_spacing) + COMBO_SPACE_CORRECTION * s
        x = COMBO_RIGHT * s - (label_w + num_w)
        # y=203 is the measured outer edge; the shared TMP baseline is a little higher.
        baseline = (COMBO_BASELINE - 4.0) * s + oy
        self._draw_run(card, label_atlas, COMBO_LABEL_TEXT, x, baseline, alpha, label_spacing)
        self._draw_run(card, num_atlas, combo, x + label_w, baseline, alpha, num_spacing)

    @staticmethod
    def _advance(atlas: _GlyphAtlas, text: str, spacing: float) -> float:
        return sum(atlas.cells[ch][6] + spacing for ch in text if ch in atlas.cells)

    def _draw_run(self, card, atlas: _GlyphAtlas, text: str, x: float, baseline: float,
                  alpha: float, spacing: float) -> None:
        pen = x
        for ch in text:
            cell = atlas.cells.get(ch)
            if cell is None:
                continue
            u0, v0, u1, v1, w, h, adv, dx, dy = cell
            if w and h:
                left, top = pen + dx, baseline + dy
                card.quad(atlas.tex, left, top, left + w, top + h,
                          (1.0, 1.0, 1.0, alpha), uv=(u0, v0, u1, v1))
            pen += adv + spacing
