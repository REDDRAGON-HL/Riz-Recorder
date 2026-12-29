"""Android 2.8.0 white card, from opened intro to centered outro."""

from __future__ import annotations

import math
import os
from array import array
from dataclasses import dataclass

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .assets import AssetStore, Texture

_CARD_VERT = """#version 330 core
in vec2 in_pos;
in vec2 in_uv;
in vec4 in_col;
uniform vec2 u_res;
out vec2 v_uv;
out vec4 v_col;
out vec2 v_pos;
void main() {
    vec2 ndc = vec2(in_pos.x / u_res.x * 2.0 - 1.0,
                    1.0 - in_pos.y / u_res.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = in_uv;
    v_col = in_col;
    v_pos = in_pos;
}
"""

_CARD_FRAG = """#version 330 core
uniform sampler2D u_tex;
uniform vec4 u_circle;
in vec2 v_uv;
in vec4 v_col;
in vec2 v_pos;
out vec4 frag;
void main() {
    frag = texture(u_tex, v_uv) * v_col;
    if (u_circle.z > 0.0) {
        float r = length(v_pos - u_circle.xy);
        float d = r - u_circle.z;
        if (u_circle.w > 0.0) d = max(d, u_circle.w - r);
        frag.a *= clamp(0.5 - d, 0.0, 1.0);
    }
}
"""

_CARD_FMT = "2f 2f 4f"
_CARD_ATTRS = ("in_pos", "in_uv", "in_col")
_NO_CLIP = (0.0, 0.0, 0.0, 0.0)


class CardBatch:
    """Tiny single-texture batch for the watch card.

    The card is a handful of quads over a white sheet; keeping it out of the
    main playfield shader (which is already at ten samplers) avoids making the
    per-fragment texture-select chain longer on integrated GPUs.
    """

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=_CARD_VERT, fragment_shader=_CARD_FRAG)
        self.verts = array("f")
        self.buf = ctx.buffer(reserve=1 << 16)
        self.vao = ctx.vertex_array(self.prog, [(self.buf, _CARD_FMT, *_CARD_ATTRS)])
        self._groups: list[tuple[Texture, tuple[float, float, float, float], list[float]]] = []

    def release(self) -> None:
        self.vao.release()
        self.buf.release()
        self.prog.release()

    def begin(self) -> None:
        self._groups = []

    def quad(self, tex: Texture, x0: float, y0: float, x1: float, y1: float,
             color, uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0), *,
             clip: tuple[float, float, float, float] = _NO_CLIP) -> None:
        u0, v0, u1, v1 = uv
        if not self._groups or self._groups[-1][0] is not tex or self._groups[-1][1] != clip:
            self._groups.append((tex, clip, []))
        verts = self._groups[-1][2]
        for (px, py, tu, tv) in (
            (x0, y0, u0, v0), (x1, y0, u1, v0), (x1, y1, u1, v1),
            (x0, y0, u0, v0), (x1, y1, u1, v1), (x0, y1, u0, v1),
        ):
            verts.extend((px, py, tu, tv, color[0], color[1], color[2], color[3]))

    def flush(self, width: int, height: int) -> None:
        if not self._groups:
            return
        self.prog["u_res"].value = (float(width), float(height))
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        for tex, clip, verts in self._groups:
            self.prog["u_circle"].value = clip
            data = array("f", verts)
            self.buf.orphan(max(1 << 16, len(data) * 4))
            self.buf.write(data.tobytes())
            tex.gl.use(0)
            self.prog["u_tex"].value = 0
            self.vao.render(moderngl.TRIANGLES, vertices=len(data) // 8)
        self._groups = []

# ---------------------------------------------------------------------------
# design-space geometry (1080x1920)

ART_D = 412.4096        # cover art diameter
ART_BG = (231, 231, 235)  # #e7e7eb disc behind the art
RIM_D = 451.143         # coloured rim disc
RIM_WHITE = 0.858       # white layer painted over the rim colour
# Thin white outline right at the cover's edge.  The prefab's `White`
# LeanCircle is Ø426.4 / thickness 8 / blur 1, but the device capture shows the
# bright line only ~2 design px wide and sitting at the art's edge (Ø412):
# the thicker part is white-on-pale-rim and invisible, so drawing it at Ø426
# with 8 px looks wrong (user: "圆盘粗细和大小不对").
RING_D = ART_D
RING_W = 2.4
RING_BLUR = 0.6
RING_ALPHA = 0.859
PILL_W = 526.0
PILL_H = 71.0
PILL_R = 35.5
PILL_WHITE = 0.55       # white layer painted over the accent colour

# text anchors (offset from screen centre, design units)
NEXT_DY = -328.39
NEXT_SIZE = 42.0
TITLE_DY = 316.2998
TITLE_SIZE = 53.0
TITLE_MAX_W = 700.0
ARTIST_DY = 378.999
ARTIST_SIZE = 32.0
PILL_DX = -263.0
PILL_DY = 455.5
PILL_TEXT_DX = -181.0
PILL_TEXT_DY = 491.0
PILL_TEXT_SIZE = 26.0
# "watch mode" (auto) icon inside the pill: a white disc whose glyph is cut
# out so the pill colour shows through (measured on the device capture).
PILL_ICON_DX = -227.5
PILL_ICON_DY = 491.0
PILL_ICON_SIZE = 65.0
WATCH_ICON_FILE = "auto.png"
CREDIT_X = 62.0
CREDIT_ILLUSTRATOR_Y = 116.25
CREDIT_DESIGNER_Y = 73.0
CREDIT_SIZE = 24.0
TEXT_COLOR = (74, 74, 74)
# Small vertical calibration (design units) between the game's TMP layout
# and PIL's ink metrics; measured from the device capture.
TEXT_ADJ_NEXT = 2.5
TEXT_ADJ_TITLE = -2.0
TEXT_ADJ_ARTIST = -3.0

# ---------------------------------------------------------------------------
# timing from PE's level4 CutIn state 1 (fully opened card)
INTRO_HOLD = 0.8
INTRO_RISE_DURATION = 1.7
INTRO_FADE_START = 1.3
INTRO_FADE_DURATION = 1.2
INTRO_CONTENT_TOTAL = 2.5
# State 1 to audio zero, calibrated from the continuous NSG PE capture.
INTRO_PREROLL = 4.75
# Treat the HUD Canvas start as state 1 for the calibrated preview timeline.
INTRO_HUD_START = 2.3
INTRO_PAUSE_HINT_START = 3.1

# Android NormalModeController/CutInPanel; omit the return to song selection.
OUTRO_TOTAL = 1.7
AP_REVEAL_START = 3.51
AP_OUTRO_TOTAL = 4.07
AP_REVEAL_DURATION = AP_OUTRO_TOTAL - AP_REVEAL_START
AP_SOUND_OFFSET = 0.02  # Original WAV start relative to the first visible retreat frame.
OUTRO_LEAD = 0.1
OUTRO_AUDIO_FADE_END = 1.5
OUTRO_AUDIO_FALLOFF = 2.5


def outro_duration(hud_mode: str) -> float:
    return AP_OUTRO_TOTAL if hud_mode == "full" else OUTRO_TOTAL


def ap_sound_start(outro_start: float | None, hud_mode: str) -> float | None:
    return outro_start + AP_SOUND_OFFSET if outro_start is not None and hud_mode == "full" else None


def natural_outro_start(clip_length: float, notes_end: float, chart_shift: float = 0.0) -> float:
    """Use the last scheduled auto judgement instead of PE's live judgement queues."""
    return max(0.0, clip_length - OUTRO_LEAD, notes_end + chart_shift)


def outro_audio_gain(elapsed: np.ndarray) -> np.ndarray:
    return np.where(elapsed < 0.0, 1.0, np.where(
        elapsed <= OUTRO_AUDIO_FADE_END, 0.5 * (1.0 - elapsed / OUTRO_AUDIO_FALLOFF), 0.0,
    )).astype(np.float32)


# cubic-bezier easings used by the game (same control points RizPlayer found)
_EASE_IN = (0.52957356, 0.00243309, 0.95873449, 0.01946477)
_EASE_OUT = (0.105226964, 0.91727496, 0.151306748, 1.0)
_EASE_HUD = (0.00106382952, 0.5003141083, 0.0, 0.999999644)
_FADE_OUT_TABLE = tuple(1.0 - (k / 100.0)**5 for k in range(101))
_HUD_FADE_TABLE = tuple(2.0 * (k / 100.0)**2 if k < 50 else
                        1.0 - 2.0 * (1.0 - k / 100.0)**2 for k in range(101))


def _tween_sample(table: tuple[float, ...], progress: float) -> float:
    x = min(100.0, max(0.0, progress * 100.0))
    i = min(99, int(x))
    return table[i] + (table[i + 1] - table[i]) * (x - i)


def _bezier_point(t: float, ax: float, ay: float, bx: float, by: float) -> float:
    u = 1.0 - t
    return 3.0 * u * u * t * ay + 3.0 * u * t * t * by + t * t * t


def _bezier_x(t: float, ax: float, bx: float) -> float:
    u = 1.0 - t
    return 3.0 * u * u * t * ax + 3.0 * u * t * t * bx + t * t * t


def bezier(x: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Cubic bezier easing y(x) with P0=(0,0), P3=(1,1)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = (lo + hi) * 0.5
        if _bezier_x(mid, ax, bx) > x:
            hi = mid
        else:
            lo = mid
    return _bezier_point((lo + hi) * 0.5, ax, ay, bx, by)


def intro_rise(elapsed: float, scale: float) -> float:
    """How far the card content has slid up, in pixels."""
    if elapsed <= INTRO_HOLD:
        return 0.0
    x = (elapsed - INTRO_HOLD) / INTRO_RISE_DURATION
    # Unity's first AnimationCurve key is at 0.0013771, not 0.
    first_key = 0.0013771057
    return 1920.0 * scale * bezier((x - first_key) / (1.0 - first_key), *_EASE_IN)


def intro_sheet_alpha(elapsed: float) -> float:
    x = (elapsed - INTRO_FADE_START) / INTRO_FADE_DURATION
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    return _tween_sample(_FADE_OUT_TABLE, x)


def intro_hud_alpha(elapsed: float) -> float:
    return _tween_sample(_HUD_FADE_TABLE, elapsed)


def intro_hud_offset(elapsed: float) -> float:
    return 960.0 * (1.0 - bezier(elapsed / 0.75, *_EASE_HUD))


def outro_progress(elapsed: float) -> float:
    return max(0.0, min(1.0, elapsed / OUTRO_TOTAL))


def outro_sheet_alpha(elapsed: float) -> float:
    p = outro_progress(elapsed)
    return 2.0 * p - p * p


def outro_badge_offset(elapsed: float, scale: float) -> float:
    """Pixel offset of the badge centre from the screen centre."""
    p = outro_progress(elapsed)
    return 2000.0 * scale * bezier(p, *_EASE_OUT) - 2000.0 * scale


@dataclass(slots=True)
class WatchMeta:
    title: str = ""
    artist: str = ""
    illustrator: str = ""
    designer: str = ""


def _mix(a: tuple[float, float, float], b: tuple[float, float, float], t: float):
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def _circle_mask(size: int, radius: float, ss: int = 4) -> Image.Image:
    n = max(2, int(size * ss))
    yy, xx = np.mgrid[0:n, 0:n]
    cx = cy = (n - 1) / 2.0
    r = radius * ss
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = np.clip(r - d + 0.5, 0.0, 1.0)
    img = Image.fromarray((alpha * 255).astype(np.uint8), "L")
    return img.resize((size, size), Image.LANCZOS)


class WatchCard:
    """Builds and draws the watch card for one renderer."""

    def __init__(self, assets: AssetStore, width: int, height: int):
        self.assets = assets
        self.width = int(width)
        self.height = int(height)
        self._badge_key: tuple | None = None
        self._badge: Texture | None = None
        self._pill: Texture | None = None
        self._icon: Texture | None = None
        self._icon_px = 0
        self._lines: dict[str, object] = {}
        self._meta: WatchMeta | None = None
        self._title_px = 0

    # -- layout ----------------------------------------------------------

    @property
    def scale(self) -> float:
        w, h = self.width, self.height
        if w <= 0 or h <= 0:
            return 1.0
        if w / h < 0.5625:
            return w / 1080.0
        return math.sqrt(w * h / (1080.0 * 1920.0))

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0

    def resize(self, width: int, height: int) -> None:
        if (width, height) == (self.width, self.height):
            return
        self.width, self.height = int(width), int(height)
        self._badge_key = None
        self._badge = None
        self._pill = None
        self._icon = None
        self._icon_px = 0
        self._lines = {}
        self._meta = None

    def reset_text(self) -> None:
        """Drop cached atlas lines (the renderer rebuilt the text atlas)."""
        self._lines = {}
        self._meta = None

    # -- text ------------------------------------------------------------

    @staticmethod
    def _fit_size(assets: AssetStore, text: str, px: float, max_w: float) -> int:
        px = max(1, int(round(px)))
        if not text:
            return px
        advance = assets.text._font(px).getlength(text)  # noqa: SLF001 - atlas helper
        if advance > max_w and advance > 0:
            px = max(5, int(px * max_w / advance))
        return px

    def prepare(self, meta: WatchMeta) -> None:
        if meta == self._meta and self._lines:
            return
        self._meta = meta
        s = self.scale
        px_next = max(1, round(NEXT_SIZE * s))
        px_title = self._fit_size(self.assets, meta.title, TITLE_SIZE * s, TITLE_MAX_W * s)
        px_artist = max(1, round(ARTIST_SIZE * s))
        px_pill = max(1, round(PILL_TEXT_SIZE * s))
        px_credit = max(1, round(CREDIT_SIZE * s))
        atlas = self.assets.text
        self._title_px = px_title
        self._lines = {
            "next": atlas.add("接下来", px_next),
            "title": atlas.add(meta.title, px_title) if meta.title else None,
            "artist": atlas.add(meta.artist, px_artist) if meta.artist else None,
            "pill": atlas.add("请观赏", px_pill),
            "illustrator": atlas.add(f"插画设计 : {meta.illustrator}", px_credit)
            if meta.illustrator else None,
            "designer": atlas.add(f"关卡设计 : {meta.designer}", px_credit)
            if meta.designer else None,
        }

    # -- textures --------------------------------------------------------

    def badge_texture(self, accent: tuple[int, int, int], cover_path: str) -> Texture:
        key = (accent, cover_path, max(1, round(RIM_D * self.scale)))
        if self._badge is not None and key == self._badge_key:
            return self._badge
        px = key[2]
        ss = 2
        n = px * ss
        rim = _mix((255.0, 255.0, 255.0), tuple(float(v) for v in accent), 1.0 - RIM_WHITE)
        rim_rgba = (int(round(rim[0])), int(round(rim[1])), int(round(rim[2])), 255)
        # Fill the whole square with the rim colour and cut the alpha later:
        # resizing a transparent-background image would darken the AA edge.
        img = Image.new("RGBA", (n, n), rim_rgba)
        draw = ImageDraw.Draw(img)
        art_px = ART_D / RIM_D * n
        art0 = (n - art_px) / 2.0
        draw.ellipse((art0, art0, art0 + art_px, art0 + art_px), fill=ART_BG + (255,))
        cover = self._load_cover(cover_path)
        if cover is not None:
            art = cover.resize((max(1, int(round(art_px))), max(1, int(round(art_px)))),
                               Image.LANCZOS, box=self._cover_box(cover))
            mask = _circle_mask(art.size[0], art.size[0] / 2.0 - 0.5)
            img.paste(art, (int(round(art0)), int(round(art0))), mask)
        # White ring just outside the cover art (prefab `White`: LeanCircle
        # Ø426.4, thickness 8, blur 1, white alpha 0.859).  It sits between the
        # art edge (Ø412.4) and the coloured rim, and was missing before.
        # Composite through an alpha mask instead of pasting a transparent
        # layer: resizing RGBA with (0,0,0,0) gaps blackens the ring's edges.
        ring_mask = Image.new("L", (n, n), 0)
        # drawn just *outside* the art edge (the capture shows the bright
        # line at r≈205 when the art ends at r≈204)
        ring_r = (RING_D + 2.0 * RING_W) / RIM_D * n
        ring_w = max(1, int(round(RING_W * self.scale * ss)))
        ImageDraw.Draw(ring_mask).ellipse(
            (n / 2.0 - ring_r / 2.0, n / 2.0 - ring_r / 2.0,
             n / 2.0 + ring_r / 2.0, n / 2.0 + ring_r / 2.0),
            outline=round(255 * RING_ALPHA), width=ring_w,
        )
        ring_mask = ring_mask.filter(ImageFilter.GaussianBlur(RING_BLUR * self.scale * ss))
        img = Image.composite(Image.new("RGBA", (n, n), (255, 255, 255, 255)),
                              img, ring_mask)
        img = img.resize((px, px), Image.LANCZOS)
        img.putalpha(_circle_mask(px, px / 2.0 - 0.5))
        if self._badge is not None:
            try:
                self._badge.gl.release()
            except Exception:
                pass
        tex = Texture(self.assets.ctx, img, "watch-badge")
        self._badge = tex
        self._badge_key = key
        return tex

    @staticmethod
    def _cover_box(img: Image.Image) -> tuple[float, float, float, float]:
        w, h = img.size
        side = min(w, h)
        return ((w - side) / 2.0, (h - side) / 2.0, (w + side) / 2.0, (h + side) / 2.0)

    @staticmethod
    def _load_cover(path: str) -> Image.Image | None:
        if not path or not os.path.exists(path):
            return None
        try:
            with Image.open(path) as img:
                rgba = img.convert("RGBA")
                if rgba.getextrema()[3][0] < 255:
                    # Transparent covers sit on the card's grey disc, not black.
                    bg = Image.new("RGBA", rgba.size, ART_BG + (255,))
                    rgba = Image.alpha_composite(bg, rgba)
                return rgba.convert("RGB")
        except Exception:
            return None

    def pill_texture(self) -> Texture:
        if self._pill is not None:
            return self._pill
        s = self.scale
        px_w = max(4, round(PILL_W * s))
        px_h = max(4, round(PILL_H * s))
        ss = 2
        n_w, n_h = px_w * ss, px_h * ss
        # Opaque white canvas + separate alpha mask avoids dark fringes when
        # the rounded rectangle is downsampled.
        img = Image.new("RGBA", (n_w, n_h), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)
        r = PILL_R * s * ss
        draw.rounded_rectangle((0, 0, n_w - 1, n_h - 1), radius=r, fill=(255, 255, 255, 255))
        mask = Image.new("L", (n_w, n_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, n_w - 1, n_h - 1), radius=r, fill=255)
        img = img.resize((px_w, px_h), Image.LANCZOS)
        img.putalpha(mask.resize((px_w, px_h), Image.LANCZOS))
        tex = Texture(self.assets.ctx, img, "watch-pill")
        self._pill = tex
        return tex

    def icon_texture(self, size_px: int) -> Texture | None:
        """White "watch mode" disc with the glyph knocked out.

        The source art is a coloured disc with a light glyph; on the card the
        disc is white and the pill colour shows through the glyph, so we use
        only the disc alpha minus the glyph.
        """
        if self._icon is not None and self._icon_px == size_px:
            return self._icon
        path = os.path.join(self.assets.root, "textures", WATCH_ICON_FILE)
        if not os.path.isfile(path):
            return None
        try:
            with Image.open(path) as raw:
                src = raw.convert("RGBA")
        except Exception:
            return None
        arr = np.asarray(src, dtype=np.float32)
        alpha = arr[..., 3] / 255.0
        glyph = (arr[..., :3].min(axis=2) > 200.0).astype(np.float32)
        mask = np.clip(alpha * (1.0 - glyph), 0.0, 1.0)
        img = Image.new("RGBA", (size_px, size_px), (255, 255, 255, 255))
        img.putalpha(
            Image.fromarray((mask * 255.0).astype(np.uint8), "L").resize(
                (size_px, size_px), Image.LANCZOS
            )
        )
        tex = Texture(self.assets.ctx, img, "watch-auto-icon")
        self._icon = tex
        self._icon_px = size_px
        return tex

    # -- drawing ---------------------------------------------------------

    def draw_intro(self, card: CardBatch, elapsed: float, meta: WatchMeta,
                   accent: tuple[int, int, int], cover_path: str,
                   show_pill: bool = True) -> None:
        s = self.scale
        self.prepare(meta)
        badge = self.badge_texture(accent, cover_path)
        pill_tex = self.pill_texture()
        atlas = self.assets.atlas_texture()
        sheet = intro_sheet_alpha(elapsed)
        if sheet > 0.0:
            card.quad(self.assets.white, 0.0, 0.0, self.width, self.height,
                      (1.0, 1.0, 1.0, sheet))
        rise = intro_rise(elapsed, s)
        cy = self.cy - rise
        badge_px = RIM_D * s
        card.quad(badge, self.cx - badge_px / 2.0, cy - badge_px / 2.0,
                  self.cx + badge_px / 2.0, cy + badge_px / 2.0, (1.0, 1.0, 1.0, 1.0))
        text_col = _rgba_f(TEXT_COLOR, 1.0)
        fade_col = _rgba_f(TEXT_COLOR, sheet)
        if self._lines.get("next") is not None:
            self._text_center(card, atlas, self._lines["next"], self.cx,
                              cy + (NEXT_DY + TEXT_ADJ_NEXT) * s, text_col)
        if self._lines.get("title") is not None:
            design_px = self._title_px / s if s > 0 else TITLE_SIZE
            title_dy = TITLE_DY - 2.0 * design_px / TITLE_SIZE + TEXT_ADJ_TITLE
            self._text_center(card, atlas, self._lines["title"], self.cx,
                              cy + title_dy * s, text_col)
        if self._lines.get("artist") is not None:
            self._text_center(card, atlas, self._lines["artist"], self.cx,
                              cy + (ARTIST_DY + TEXT_ADJ_ARTIST) * s, text_col)
        # "请观赏" pill (prefab BottomInfo): fades with the white sheet.
        if show_pill and sheet > 0.001:
            pill_w, pill_h = PILL_W * s, PILL_H * s
            accent_col = _mix((255.0, 255.0, 255.0), tuple(float(v) for v in accent),
                              1.0 - PILL_WHITE)
            card.quad(
                pill_tex,
                self.cx + PILL_DX * s, cy + PILL_DY * s,
                self.cx + PILL_DX * s + pill_w, cy + PILL_DY * s + pill_h,
                (accent_col[0] / 255.0, accent_col[1] / 255.0, accent_col[2] / 255.0, sheet),
            )
            icon_px = max(4, round(PILL_ICON_SIZE * s))
            icon = self.icon_texture(icon_px)
            if icon is not None:
                icon_size = PILL_ICON_SIZE * s
                card.quad(
                    icon,
                    self.cx + PILL_ICON_DX * s - icon_size / 2.0,
                    cy + PILL_ICON_DY * s - icon_size / 2.0,
                    self.cx + PILL_ICON_DX * s + icon_size / 2.0,
                    cy + PILL_ICON_DY * s + icon_size / 2.0,
                    (1.0, 1.0, 1.0, sheet),
                )
            if self._lines.get("pill") is not None:
                # left-anchored at the pill's text origin, vertically centred
                self._text(card, atlas, self._lines["pill"],
                           self.cx + PILL_TEXT_DX * s, cy + PILL_TEXT_DY * s, fade_col,
                           align="left")
        # credits stay put while the content rises
        if self._lines.get("illustrator") is not None:
            self._text(
                card, atlas, self._lines["illustrator"],
                CREDIT_X * s, self.height - CREDIT_ILLUSTRATOR_Y * s, fade_col, align="left",
            )
        if self._lines.get("designer") is not None:
            self._text(
                card, atlas, self._lines["designer"],
                CREDIT_X * s, self.height - CREDIT_DESIGNER_Y * s, fade_col, align="left",
            )

    def draw_outro(self, card: CardBatch, elapsed: float, accent: tuple[int, int, int],
                   cover_path: str, *, play: bool = False) -> None:
        s = self.scale
        badge = self.badge_texture(accent, cover_path)
        sheet = outro_sheet_alpha(elapsed)
        if sheet <= 0.001:
            return
        card.quad(self.assets.white, 0.0, 0.0, self.width, self.height,
                  (1.0, 1.0, 1.0, sheet))
        badge_px = RIM_D * s
        # In the AP capture the cover enters before the rest of the white card settles.
        cover_elapsed = elapsed + 0.10 if play else elapsed
        cy = self.cy + outro_badge_offset(cover_elapsed, s)
        card.quad(badge, self.cx - badge_px / 2.0, cy - badge_px / 2.0,
                  self.cx + badge_px / 2.0, cy + badge_px / 2.0, (1.0, 1.0, 1.0, 1.0))
    # -- primitives ------------------------------------------------------

    @staticmethod
    def _text_scaled(card: CardBatch, atlas: Texture, line, cx: float,
                     ink_bottom: float, k: float, color) -> None:
        w = line.width * k
        h = line.height * k
        left = cx - w / 2.0
        top = ink_bottom - h
        card.quad(atlas, left, top, left + w, top + h, color,
                  uv=(line.u0, line.v0, line.u1, line.v1))

    @staticmethod
    def _text_center(card: CardBatch, atlas: Texture, line, cx: float, cy: float,
                     color) -> None:
        left = cx + line.x_off - 1 - line.width / 2.0
        top = cy + line.y_off - 1 - line.height / 2.0
        card.quad(atlas, left, top, left + line.width, top + line.height, color,
                  uv=(line.u0, line.v0, line.u1, line.v1))

    @staticmethod
    def _text(card: CardBatch, atlas: Texture, line, x: float, cy: float, color,
              align: str = "center") -> None:
        """Draw one atlas line: vertically ink-centred, optional horizontal anchor."""
        if align == "left":
            left = x + line.x_off - 1
        else:
            left = x + line.x_off - 1 - line.width / 2.0
        top = cy + line.y_off - 1 - line.height / 2.0
        card.quad(atlas, left, top, left + line.width, top + line.height, color,
                  uv=(line.u0, line.v0, line.u1, line.v1))


def _rgba_f(rgb: tuple[int, int, int], alpha: float):
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, max(0.0, min(1.0, alpha)))
