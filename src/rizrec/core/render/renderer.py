"""The Rizline playfield renderer (RizPlayer-compatible layout)."""

from __future__ import annotations

import bisect
import math
import struct
import time
from dataclasses import dataclass

import moderngl

from ..chart.chart import (
    NOTE_DRAG,
    NOTE_HOLD,
    NOTE_TAP,
    Chart,
    Color,
    NoteState,
    color_at,
    find_value,
)
from ..chart.easing import ease
from . import ap
from . import hitfx
from . import hud
from . import watch
from .assets import (
    TEX_CIRCLE,
    TEX_DRAG,
    TEX_HITFX,
    TEX_HOLD,
    TEX_NOTEBG,
    TEX_RING,
    TEX_SIDE,
    TEX_TEXT,
    TEX_WHITE,
    AssetStore,
)
from .mesh import MeshBuilder

LINE_W_BASE = 0.045 * 360.0 / (3.3125 * 2.0)  # ~2.4453 px on a 360px canvas
# The game draws easeZero/easeOne instant-x jumps with a separate thin line
# (not the 0.045 LineRenderer ribbon).  Measured against the device capture:
# the jumper is about one third of the judged-line width.
INSTANT_LINE_RATIO = 1.0 / 3.0
# Exact values at the ribbon's fixed sampling points, not interpolated easing.
_LINE_STEPS = tuple(step / 100.0 for step in range(101))
_LINE_EASE = tuple(tuple(ease(kind, t) for t in _LINE_STEPS) for kind in range(19))
JUDGE_RING_RATIO = 16.0 / 360.0
HITFX_DURATION = hitfx.HITFX_DURATION
DEFAULT_EFFECT = Color(200, 200, 200, 255)


@dataclass
class RenderSettings:
    speed: float = 6.0
    revelation: float = 1.0
    scale: float = 1.0
    offset: float = 0.0
    show_watermark: bool = True
    artist: str = ""
    song_name: str = ""
    copyright_text: str = ""  # user-supplied; empty hides the mark
    judge_ratio: float | None = None  # judge line y / height, None = RizPlayer formula
    illustrator: str = ""
    designer: str = ""
    cover_path: str = ""
    hud_mode: str = "auto"  # "auto" shows the watch-mode pill on the card
    intro: bool = False
    outro: bool = False
    intro_preroll: float = watch.INTRO_PREROLL
    outro_start: float | None = None  # chart time where the outro card begins
    pe_notes: bool = True
    pe_rings: bool = True


def _rgba(c: Color, alpha: float = 1.0):
    return (c.r / 255.0, c.g / 255.0, c.b / 255.0, c.a / 255.0 * alpha)


def _f32(v: float) -> float:
    """Round to single precision (native tick comparisons)."""
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except (OverflowError, struct.error):
        return v


def _ring_color_at(events, tick: float):
    """SetRing semantics: a key applies once tick has passed it, so an exact
    key tick keeps the previous key's ``endColor``."""
    if not events:
        return None
    if len(events) > 1:
        t = _f32(tick)
        lo, hi = 0, len(events)
        while lo < hi:
            mid = (lo + hi) // 2
            if _f32(events[mid].time) < t:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(events) and _f32(events[lo].time) == t:
            key = events[max(0, lo - 1)]
            if lo == 0 or abs(_f32(t - _f32(key.time))) <= 1e-6:
                return key.start
            return key.end
    return color_at(events, tick)


def _pe_ring_rgba(events, tick: float) -> tuple[float, float, float, float]:
    lo, hi = 0, len(events)
    while lo < hi:
        mid = (lo + hi) // 2
        if _f32(events[mid].time) < tick:
            lo = mid + 1
        else:
            hi = mid
    key = events[max(0, lo - 1)]
    a = _rgba(key.start)
    if lo == 0 or lo == len(events):
        return a
    start_tick = _f32(key.time)
    span = _f32(_f32(events[lo].time) - start_tick)
    if span <= 1e-6:
        return a
    p = _f32(_f32(tick - start_tick) / span)
    b = _rgba(key.end)
    return tuple(x + (y - x) * p for x, y in zip(a, b))


def _pe_ring_progress(ease_kind: int, numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        if numerator == 0.0:
            return 0.0
        p = 1.0 if math.copysign(1.0, numerator) == math.copysign(1.0, denominator) else 0.0
    else:
        p = max(0.0, min(1.0, _f32(numerator / denominator)))
    table = _LINE_EASE[ease_kind] if 0 <= ease_kind < len(_LINE_EASE) else _LINE_STEPS
    x = _f32(p * 100.0)
    i = int(x)
    a = _f32(table[i])
    if i == 100:
        return a
    b = _f32(table[i + 1])
    return max(0.0, min(1.0, _f32(a + _f32(_f32(b - a) * (x - i)))))


def _curve_stride(p, q, window_speed: float) -> int:
    """Native sampling step (20/10/5/2/1) for one chart segment."""
    length = math.hypot((q.x - p.x) * 5.625, window_speed * (q.fp - p.fp))
    if p.canvas != q.canvas:
        if length < 0.5:
            return 20
        if length < 1.5:
            return 10
        if length < 2.5:
            return 5
        return 2 if length < 3.5 else 1
    if length < 0.25:
        return 20
    if length < 0.5:
        return 10
    if length < 1.0:
        return 5
    return 2 if length < 2.0 else 1


class Renderer:
    def __init__(
        self,
        ctx: moderngl.Context,
        chart: Chart,
        assets: AssetStore,
        width: int,
        height: int,
        settings: RenderSettings | None = None,
    ):
        self.ctx = ctx
        self.chart = chart
        self.assets = assets
        self.width = int(width)
        self.height = int(height)
        self.settings = settings or RenderSettings()
        self.mesh = MeshBuilder(ctx, assets)
        self._bucket_secs = 1.0
        self._ring_buckets: dict[int, list[int]] = {}
        self._pe_ring_buckets: dict[int, list[int]] = {}
        self._pe_ring_ticks: dict[int, tuple[float, ...]] = {}
        self._ring_by_canvas: dict[int, list[int]] = {}
        self._build_ring_index()
        self._text_lines: dict[str, object] = {}
        self.watch_card = watch.WatchCard(assets, self.width, self.height)
        self.all_perfect = ap.AllPerfect(assets)
        self.card = watch.CardBatch(ctx)
        self.hud = hud.Hud(assets, self.width, self.height)
        self._build_text()
        try:
            self.hud.prewarm(self.chart, self._watch_accent(0.0))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # layout helpers

    def release(self) -> None:
        self.mesh.release()
        self.card.release()
        self.all_perfect.release()

    def prepare_outro(self) -> None:
        if self.settings.outro and self.settings.hud_mode == "full":
            self.all_perfect.prewarm()

    @property
    def real_speed(self) -> float:
        return (215.0 / 32.0 + self.settings.speed) * (10.0 / 129.0)

    def metrics(self) -> tuple[float, float, float, float, float]:
        """Mobile scene: (scene_scale, unit_px, origin_y, judge_y, field_width)."""
        w, h = self.width, self.height
        aspect = w / h
        capped = min(aspect, 18.0 / 29.0)
        scene_scale = capped / (5.625 / 10.0)
        unit = h * scene_scale / 10.0
        extra = max(0.0, capped - 5.625 / 10.0)
        origin = h * (0.5 + extra * (64.0 / 9.0) / 10.0)
        judge = origin + 2.4 * unit
        return scene_scale, unit, origin, judge, 5.625 * unit

    def judge_offset(self) -> float:
        _, _, _, judge, _ = self.metrics()
        return judge - self.height / 2.0

    def _build_ring_index(self) -> None:
        """环按秒 + 画布建桶，帧内只遍历可能出环的线。"""
        chart = self.chart
        timing = chart.timing
        step = self._bucket_secs
        for i, line in enumerate(chart.lines):
            pts = line.points
            if not pts or not line.ring_color:
                continue
            a = timing.tick_to_seconds(pts[0].time)
            b = timing.tick_to_seconds(pts[-1].time)
            for bucket in range(int(a // step), int(b // step) + 1):
                self._ring_buckets.setdefault(bucket, []).append(i)
            ticks = tuple(_f32(t) for t in line.times)
            self._pe_ring_ticks[i] = ticks
            a = timing.tick_to_seconds(ticks[0] - max(1e-7, abs(ticks[0]) * 2.0**-23))
            b = timing.tick_to_seconds(ticks[-1] + max(1e-7, abs(ticks[-1]) * 2.0**-23))
            for bucket in range(int(a // step), int(b // step) + 1):
                self._pe_ring_buckets.setdefault(bucket, []).append(i)
            for canvas_index in {p.canvas for p in pts}:
                self._ring_by_canvas.setdefault(canvas_index, []).append(i)

    def resize(self, width: int, height: int) -> None:
        if (width, height) == (self.width, self.height):
            return
        self.width = int(width)
        self.height = int(height)
        self.watch_card.resize(self.width, self.height)
        self.hud.resize(self.width, self.height)
        self.watch_card.reset_text()
        self.assets.reset_text()
        self._build_text()
        # Re-bake the HUD textures at the new size now, not on the first HUD
        # frame (that hitch looked like a low frame rate at the entrance).
        try:
            self.hud.prewarm(self.chart, self._watch_accent(0.0))
        except Exception:
            pass

    def update_meta(self) -> None:
        self.watch_card.reset_text()
        self.assets.reset_text()
        self._build_text()

    def _watch_meta(self) -> watch.WatchMeta:
        st = self.settings
        return watch.WatchMeta(
            title=st.song_name or self.chart.song_name or "Untitled",
            artist=st.artist,
            illustrator=st.illustrator or "",
            designer=st.designer or "",
        )

    def _watch_accent(self, tick: float) -> tuple[int, int, int]:
        state = self.chart.theme_state(tick)
        color = self.chart.theme_color(state.active_theme, 2)
        return (color.r, color.g, color.b)

    def _hud_alpha(self, raw_time: float) -> float:
        """PE HUD CanvasGroup: 1 s InOutQuad, independent of the white card."""
        st = self.settings
        if not st.intro:
            return 1.0
        return watch.intro_hud_alpha(raw_time + st.intro_preroll - watch.INTRO_HUD_START)

    def _auto_layout(self) -> tuple[float, float]:
        # The Auto panel is anchored to the lower half of the reference Canvas.
        w, h = self.width, self.height
        s = min(w / 1080.0, h / 1920.0)
        if w * 1920 > h * 1080:
            s = math.sqrt((w / 1080.0) * (h / 1920.0))
        lift = max(0.0, h * 0.5 - 480.0 * s) * 0.218
        return s, h - lift

    def _build_text(self) -> None:
        s, _ = self._auto_layout()
        song = self.settings.song_name or self.chart.song_name or "Untitled"
        artist = self.settings.artist or ""
        copy_text = (self.settings.copyright_text or "").strip()
        # PE TrackName uses Best Fit (3–53) in a fixed-width box.
        lo, hi = max(1, round(3 * s)), max(1, round(53 * s))
        max_width = 491.3633 * s
        while lo < hi:
            size = (lo + hi + 1) // 2
            if self.assets.text.measure(song, size) <= max_width:
                lo = size
            else:
                hi = size - 1
        px = max(1, round(24 * s))
        self._text_lines = {
            "song": self.assets.text.add(song, lo),
            "artist": self.assets.text.add(artist, px) if artist else None,
            "copy": self.assets.text.add(copy_text, px) if copy_text else None,
        }

    def _draw_text(
        self,
        line,
        x: float,
        ink_bottom: float,
        color: Color,
        align: str = "left",
        alpha: float = 1.0,
    ) -> None:
        if line is None:
            return
        # ``ink_bottom`` is the bottom of the glyph ink (the visual baseline
        # for text without descenders).
        top = ink_bottom - line.height + 1
        if align == "right":
            left = x - line.advance + line.x_off - 1
        else:
            left = x + line.x_off - 1
        self.mesh.quad(
            TEX_TEXT,
            left,
            top,
            left + line.width,
            top + line.height,
            _rgba(color, alpha),
            mode=1,
            uv=(line.u0, line.v0, line.u1, line.v1),
        )

    # ------------------------------------------------------------------
    # main frame

    def render(self, time_seconds: float) -> None:
        chart = self.chart
        st = self.settings
        w, h = self.width, self.height
        raw_time = time_seconds
        intro_t = raw_time + st.intro_preroll if st.intro else -1.0
        outro_t = raw_time - st.outro_start if st.outro and st.outro_start is not None else -1.0
        # An opaque white card replaces the entire playfield, including its HUD.
        if outro_t >= watch.OUTRO_TOTAL or 0.0 <= intro_t <= watch.INTRO_FADE_START:
            self.card.begin()
            self._draw_watch_cards(intro_t, outro_t)
            self.card.flush(w, h)
            return
        chart_time_raw = raw_time - chart.chart_delay - st.offset
        time_seconds = max(0.0, chart_time_raw)

        tick = chart.timing.seconds_to_tick(time_seconds)
        cam_scale = max(0.001, find_value(chart.camera_scale, tick))
        scale = cam_scale * st.revelation * st.scale
        cam_x = find_value(chart.camera_x, tick)
        flow = self.real_speed
        scene_scale, unit, origin_y, judge_y, field_w = self.metrics()
        half_w = w / 2.0

        # canvas state --------------------------------------------------
        cpos: dict[int, tuple[float, float]] = {}
        for canvas in chart.canvases:
            cpos[canvas.index] = (
                (canvas.x_at(tick) - cam_x) * scale * field_w,
                canvas.floor_at(time_seconds),
            )

        # theme / riztime state -----------------------------------------
        theme = chart.theme_state(tick)
        circle = (0.0, 0.0, 0.0, 0.0)
        if theme.transition is None:
            c0 = chart.theme_color(theme.active_theme, 0)
            c1 = chart.theme_color(theme.active_theme, 1)
            c0_in = c0
            c1_in = c1
        else:
            tr = theme.transition
            c0 = chart.theme_color(tr.outside_theme, 0)
            c1 = chart.theme_color(tr.outside_theme, 1)
            c0_in = chart.theme_color(tr.inside_theme, 0)
            c1_in = chart.theme_color(tr.inside_theme, 1)
            entering = tr.kind == "entering"
            cx = half_w
            # Mobile ChallengeTimeControl: enter from the bottom edge, exit
            # from the top edge; the mask sprite is a 512px circle at 30x.
            cy = float(h) if entering else 0.0
            max_r = (512.0 / 200.0) * 30.0 * unit
            circle = (cx, cy, max_r * tr.mask_progress, 1.0)

        effect_color = chart.effect_color(tick, theme)

        import os

        if os.environ.get("RIZREC_DEBUG_RENDER"):
            print(
                "render",
                "time", round(time_seconds, 4),
                "tick", round(tick, 4),
                "scale", round(scale, 4),
                "camx", round(cam_x, 4),
                "c0", c0,
                "c1", c1,
                "theme", theme.active_theme,
                "trans", theme.transition.kind if theme.transition else None,
                "size", (w, h),
                flush=True,
            )

        mesh = self.mesh
        import os as _os

        _split = bool(_os.environ.get("RIZREC_DEBUG_SPLIT"))
        _timing = bool(_os.environ.get("RIZREC_SECTION_TIMES"))
        _t_last = [time.perf_counter()]
        _t_times: dict[str, float] = {}

        def _flush(label: str) -> None:
            if _split:
                mesh.flush(w, h, circle)
                print("section", label, "err", self.ctx.error, flush=True)
            if _timing:
                now = time.perf_counter()
                _t_times[label] = (now - _t_last[0]) * 1000.0
                _t_last[0] = now
                if label == "hitfx":
                    print(
                        "sections " + " ".join(f"{k}={v:.1f}" for k, v in _t_times.items()),
                        flush=True,
                    )

        # 1. background -------------------------------------------------
        mesh.quad(0, 0.0, 0.0, w, h, _rgba(c0), _rgba(c0_in), 0)
        _flush("background")

        # 2. line bodies ------------------------------------------------
        line_w = max(0.5, 0.045 * unit * scale)
        top_cull = judge_y - h * 1.5
        # 判定线只在画布 floor 窗口内绘制（前 8 / 后 3 单位）。
        window_speed = ((st.speed - 1.0) / 9.0) * 7.0 + 6.0
        if not math.isfinite(window_speed) or window_speed <= 0.0:
            window_speed = self.real_speed * 10.0
        ahead = 8.0 / window_speed
        behind = 3.0 / window_speed
        cwin: dict[int, tuple[float, float]] = {}
        native_floors: dict[int, float] = {}
        for canvas in chart.canvases:
            base = canvas.native_floor_at(time_seconds)
            cwin[canvas.index] = (base - behind, base + ahead)
            native_floors[canvas.index] = base

        def _window_overlaps(pa, pb) -> bool | None:
            wa = cwin.get(pa.canvas)
            wb = cwin.get(pb.canvas)
            if wa is None or wb is None:
                return None
            start, end = pa.fp, pb.fp
            return (start <= wa[1] or end <= wb[1]) and (start >= wa[0] or end >= wb[0])

        def _flush_run(run: list[tuple], width: float | None = None,
                       cap_start: bool = True, cap_end: bool = True) -> None:
            if not run:
                return
            w = line_w if width is None else width
            if len(run) == 1:
                x, y, col = run[0]
                r = w * 0.5
                mesh.quad(TEX_CIRCLE, x - r, y - r, x + r, y + r, col, mode=1)
                return
            mesh.line_strip(
                run,
                w,
                cap_start=cap_start,
                cap_end=cap_end,
            )

        y_scale = h * scene_scale * flow * scale
        rev_floor: dict[int, float] = {}
        if not st.pe_rings:
            # The previous renderer adds rings when reverse flow crosses old lines.
            for canvas in chart.canvases:
                if not canvas.speed_values:
                    continue
                si = max(0, bisect.bisect_right(canvas.speed_times, time_seconds) - 1)
                if canvas.speed_values[si] < 0.0:
                    rev_floor[canvas.index] = canvas.floor_at(time_seconds)
        for line in chart.draw_lines:
            if len(line.points) < 2:
                continue
            # Cheap per-line cull: only a few dozen of the (often thousands of)
            # lines are on screen, and projecting every point of the rest was
            # the hot loop.  Matches the old max(ys)/min(ys) skip exactly.
            lo = hi = None
            for _ci, _fmn, _fmx in line.canvas_bounds:
                _cp = cpos.get(_ci)
                if _cp is None:
                    lo = None
                    break
                _a = _fmn - _cp[1]
                _b = _fmx - _cp[1]
                lo = _a if lo is None else min(lo, _a)
                hi = _b if hi is None else max(hi, _b)
            if lo is not None and (
                judge_y - lo * y_scale < top_cull or judge_y - hi * y_scale > h
            ):
                continue
            pts = line.points
            outer = _window_overlaps(pts[0], pts[-1])
            if outer is False:
                continue
            overlay = color_at(line.line_color, tick)
            line_width = line_w
            proj = []
            colors = []
            for pt in pts:
                cp = cpos.get(pt.canvas)
                if cp is None:
                    proj = None
                    break
                proj.append(
                    (
                        half_w + pt.x * scale * field_w + cp[0],
                        judge_y - (pt.fp - cp[1]) * y_scale,
                    )
                )
                colors.append(pt.color.mix(overlay) if overlay is not None else pt.color)
            if proj is None:
                continue
            ys = [p[1] for p in proj]
            if max(ys) < top_cull or min(ys) > h:
                continue

            is_two_dot = len(pts) == 2
            run: list[tuple] = []
            run_w = line_width
            run_cap_start = True
            prev_static = False
            prev_end_raw = None
            prev_ease = None

            for i in range(len(pts) - 1):
                p, q = pts[i], pts[i + 1]
                x1, y1 = proj[i]
                x2, y2 = proj[i + 1]
                screen = not (max(y1, y2) < top_cull or min(y1, y2) > h)

                if outer is None:
                    visible = screen
                elif outer:
                    win = _window_overlaps(p, q)
                    visible = screen if win is None else (screen and win)
                else:
                    visible = False

                if not visible:
                    _flush_run(run, run_w)
                    run = []
                    prev_static = False
                    prev_end_raw = None
                    continue

                c1_seg, c2_seg = colors[i], colors[i + 1]
                same_color = c1_seg == c2_seg
                lc1 = _rgba(c1_seg)
                lc2 = lc1 if same_color else _rgba(c2_seg)
                # A true chart "dot": the same addressed point twice.
                if (
                    is_two_dot
                    and p.canvas == q.canvas
                    and p.time == q.time
                    and p.x == q.x
                    and p.fp == q.fp
                    and same_color
                ):
                    _flush_run(run, run_w)
                    run = []
                    prev_static = False
                    prev_end_raw = None
                    r = line_w * 0.5
                    mesh.quad(TEX_CIRCLE, x1 - r, y1 - r, x1 + r, y1 + r, lc1, mode=1)
                    continue

                # 静态线墙：同一画布内 fp 跨度 >100（跨画布不算）。
                huge = p.canvas == q.canvas and abs(q.fp - p.fp) > 100.0
                if huge:
                    _flush_run(run, run_w)
                    run = []
                    prev_static = False
                    # Static backdrop: clip to the screen; the rear cover
                    # provides the real fade-out at the bottom.
                    lo = max(min(y1, y2), top_cull)
                    hi = min(max(y1, y2), float(h))
                    if hi - lo < 0.5 or y1 == y2:
                        continue
                    t_lo = (lo - y1) / (y2 - y1)
                    t_hi = (hi - y1) / (y2 - y1)
                    if t_lo > t_hi:
                        t_lo, t_hi = t_hi, t_lo
                    col_lo = colors[i].lerp(colors[i + 1], max(0.0, min(1.0, t_lo)))
                    col_hi = colors[i].lerp(colors[i + 1], max(0.0, min(1.0, t_hi)))
                    if overlay is not None:
                        col_lo = col_lo.mix(overlay)
                        col_hi = col_hi.mix(overlay)
                    x_lo = x1 + (x2 - x1) * t_lo
                    x_hi = x1 + (x2 - x1) * t_hi
                    mesh.line_quad_grad(
                        x_lo, lo, x_hi, hi, line_width, _rgba(col_lo), _rgba(col_hi)
                    )
                    continue

                static = p.canvas == q.canvas
                seg_w = line_width
                # Native groups positions by the authored 8-bit point colour
                # (LineRenderer only carries start/end colours), not by the
                # theme-tinted colour used for drawing.
                merge = (
                    bool(run)
                    and prev_static
                    and static
                    and seg_w == run_w
                    and prev_end_raw == p.color
                    and p.color == q.color
                )
                affine = p.ease == 0 or x1 == x2 or p.ease in (13, 14)
                curve = _LINE_EASE[p.ease] if 0 <= p.ease < len(_LINE_EASE) else _LINE_STEPS
                frm, to = curve[0], curve[-1]
                dx, dy = x2 - x1, y2 - y1
                px = x1 + dx * frm
                endx = x1 + dx * to

                # ease13/14 跳变是一条独立细线，run 在接缝处断开。
                src_x = None
                if prev_ease == 13 and i > 0:
                    src_x = proj[i - 1][0]
                elif p.ease == 14:
                    src_x = x1
                if src_x is not None and abs(px - src_x) > 0.5 and 0.0 <= y1 <= h:
                    mesh.line_quad(
                        src_x, y1, px, y1, line_w * INSTANT_LINE_RATIO, lc1
                    )
                    if run:
                        _flush_run(run, run_w, cap_start=run_cap_start, cap_end=False)
                    run_w = seg_w
                    run = [(px, y1, lc1)]
                    run_cap_start = False
                    merge = True

                # 按原生步长采样（20/10/5/2/1），与 Unity 截面一一对应。
                stride = _curve_stride(p, q, window_speed) if (merge or not affine) else 1
                if affine and not merge:
                    _flush_run(run, run_w, cap_start=run_cap_start)
                    run_w = seg_w
                    run = [(px, y1, lc1), (endx, y2, lc2)]
                    run_cap_start = True
                elif affine:
                    if abs(run[-1][0] - px) > 1e-9 or abs(run[-1][1] - y1) > 1e-9:
                        run.append((px, y1, lc1))
                    last = (99 // stride) * stride
                    ex = (to - frm) * dx
                    step = stride
                    while step <= last:
                        if step > 2 * stride and step < last - stride:
                            step = last - stride
                        t = _LINE_STEPS[step]
                        col = lc1 if same_color else _rgba(c1_seg.lerp(c2_seg, t))
                        run.append((px + ex * t, y1 + dy * t, col))
                        step += stride
                    run.append((endx, y2, lc2))
                else:
                    if not merge:
                        _flush_run(run, run_w, cap_start=run_cap_start)
                        run_w = seg_w
                        run = [(px, y1, lc1)]
                        run_cap_start = True
                    for step in range(stride, 100, stride):
                        t = _LINE_STEPS[step]
                        col = lc1 if same_color else _rgba(c1_seg.lerp(c2_seg, t))
                        run.append((x1 + dx * curve[step], y1 + dy * t, col))
                    run.append((endx, y2, lc2))
                prev_static = static
                prev_end_raw = q.color
                prev_ease = p.ease

            _flush_run(run, run_w, cap_start=run_cap_start)

        # 3. rear cover (bottom band centred on the judge line) ---------
        _flush("lines")
        self._draw_cover_band(-2.4, False, c0, c0_in)
        _flush("rearcover")

        # 4. hold bodies (geometry only) ---------------------------------
        hold_body_by_index: dict[int, tuple] = {}
        for note in chart.notes:
            if note.kind != NOTE_HOLD:
                continue
            if tick > note.end_tick:
                continue
            hit = tick >= note.tick
            if hit:
                x = half_w + self._line_x(note, tick, cpos, scale, field_w)
                y = 0.0
            else:
                cp = cpos.get(note.start_canvas)
                if cp is None:
                    continue
                y = -(note.start_floor - cp[1]) * y_scale
                # The top cover (drawn later) fades notes in; do not clip early.
                if y < -h * 1.5:
                    continue
                x = half_w + self._note_base_x(note, cpos, scale, field_w)
            body_fade = 1.0
            ce = cpos.get(note.end_canvas)
            if ce is None:
                continue
            end_y = -(note.end_floor - ce[1]) * y_scale
            if abs(end_y - y) <= 0.05:
                continue
            body_w = 0.192 * unit * scale
            edge_w = body_w * 0.25
            hold_body_by_index[note.index] = (
                x,
                judge_y + y,
                judge_y + end_y,
                body_w,
                edge_w,
                _rgba(c1, body_fade),
                _rgba(c1_in, body_fade),
                body_fade,
            )

        def _hold_fill(rec) -> None:
            x, head, tail, body_w, _edge_w, col, col_in, _fade = rec
            if tail < head:
                y0, v0, y1, v1 = tail, 0.0, head, 0.125
            else:
                y0, v0, y1, v1 = head, 0.125, tail, 0.0
            mesh.quad(
                TEX_HOLD,
                x - body_w * 0.5,
                y0,
                x + body_w * 0.5,
                y1,
                col,
                col_in,
                mode=4 if st.pe_notes else 1,
                uv=(0.0, v0, 1.0, v1),
            )

        def _hold_edges(rec) -> None:
            x, head, tail, body_w, edge_w, _col, _col_in, fade = rec
            black = (0.0, 0.0, 0.0, fade)
            mid = (head + tail) * 0.5
            for edge_x in (x - body_w * 0.5 - edge_w, x + body_w * 0.5):
                # The head half is solid black; the tail half follows the strip.
                lo, hi = (head, mid) if head <= mid else (mid, head)
                if hi - lo > 0.05:
                    mesh.quad(TEX_WHITE, edge_x, lo, edge_x + edge_w, hi, black)
                if abs(tail - mid) > 0.05:
                    if tail < mid:
                        y0, v0, y1, v1 = tail, 0.0, mid, 0.125
                    else:
                        y0, v0, y1, v1 = mid, 0.125, tail, 0.0
                    mesh.quad(
                        TEX_HOLD,
                        edge_x,
                        y0,
                        edge_x + edge_w,
                        y1,
                        black,
                        mode=1,
                        uv=(0.0, v0, 1.0, v1),
                    )

        # 6. note heads --------------------------------------------------
        _flush("holds")
        drags: list[tuple] = []
        hold_notes: list[tuple] = []
        tap_bgs: list[tuple] = []
        tap_fills: list[tuple] = []
        for note in chart.notes:
            canvas_obj = chart.canvas_by_index.get(note.start_canvas)
            if canvas_obj is not None and tick < canvas_obj.activation_tick:
                continue
            if note.kind != NOTE_HOLD:
                if tick >= note.tick:
                    continue
            else:
                if time_seconds >= note.end_sec + 0.25:
                    continue
            hit = tick >= note.tick
            if hit:
                y = 0.0
            else:
                cp = cpos.get(note.start_canvas)
                if cp is None:
                    continue
                y = -(note.start_floor - cp[1]) * y_scale
                if y < -h * 1.5:
                    continue
            if note.kind == NOTE_HOLD and hit:
                x = half_w + self._line_x(note, tick, cpos, scale, field_w)
            else:
                x = half_w + self._note_base_x(note, cpos, scale, field_w)
            # No manual top fade: the 1-unit top cover gradient does it.
            fade = 1.0
            head_scale = 1.0
            if note.kind == NOTE_HOLD and time_seconds > note.end_sec:
                u = (time_seconds - note.end_sec) / 0.25
                head_scale = 1.0 - min(1.0, u) * min(1.0, u)
                if head_scale <= 0.0:
                    continue
            sy = judge_y + y
            note_unit = unit * scale * head_scale

            if note.kind == NOTE_DRAG:
                drags.append((x, sy, 0.60 * note_unit, fade))
            elif note.kind == NOTE_HOLD:
                hold_notes.append(
                    (x, sy, note_unit, fade, hold_body_by_index.get(note.index))
                )
            else:
                tap_bgs.append((x, sy, 0.48 * note_unit, fade))
                tap_fills.append((x, sy, 0.2664 * note_unit, fade, (c1, c1_in)))

        def _head_quad(tid: int, x, sy, d, color, color2=None, mode: int = 1) -> None:
            mesh.quad(
                tid,
                x - d * 0.5,
                sy - d * 0.5,
                x + d * 0.5,
                sy + d * 0.5,
                color,
                color2,
                mode=mode,
            )

        # 6b. hold note：头背景+黑环 → 身体（边、填充）→ 白色核心。
        def _draw_hold_note(rec) -> None:
            x, sy, note_unit, fade, body = rec
            _head_quad(TEX_NOTEBG, x, sy, 0.48 * note_unit, (1.0, 1.0, 1.0, fade), mode=0)
            if body is not None:
                _hold_edges(body)
                _hold_fill(body)
            # The black ring hugs the white core and stays *above* the body, so
            # the bar ends underneath the head's outline instead of crossing it.
            _head_quad(TEX_CIRCLE, x, sy, 0.3264 * note_unit, (0.0, 0.0, 0.0, fade))
            _head_quad(TEX_CIRCLE, x, sy, 0.2304 * note_unit, (1.0, 1.0, 1.0, fade))

        # 6c. drag rings, above the hold stack (device: drag sits above hold).
        def _draw_drag_rings() -> None:
            for x, sy, d, fade in drags:
                _head_quad(TEX_DRAG, x, sy, d, (1.0, 1.0, 1.0, fade), mode=0)

        # 6d. tap stack, topmost: white background -> theme core.
        def _draw_tap_stack() -> None:
            for x, sy, d, fade in tap_bgs:
                _head_quad(TEX_NOTEBG, x, sy, d, (1.0, 1.0, 1.0, fade), mode=0)
            for x, sy, d, fade, col in tap_fills:
                _head_quad(TEX_CIRCLE, x, sy, d, _rgba(col[0], fade), _rgba(col[1], fade),
                           mode=4 if st.pe_notes else 1)

        # PE depth offsets belong to the sprites, not to an entire Hold.
        if st.pe_notes:
            for x, sy, u, fade, body in hold_notes:
                _head_quad(TEX_NOTEBG, x, sy, 0.48 * u, (1.0, 1.0, 1.0, fade), mode=0)
            for _, _, _, _, body in hold_notes:
                if body is not None:
                    _hold_edges(body)
            for _, _, _, _, body in hold_notes:
                if body is not None:
                    _hold_fill(body)
            for x, sy, u, fade, _ in hold_notes:
                _head_quad(TEX_CIRCLE, x, sy, 0.3264 * u, (0.0, 0.0, 0.0, fade))
            for x, sy, u, fade, _ in hold_notes:
                _head_quad(TEX_CIRCLE, x, sy, 0.2304 * u, (1.0, 1.0, 1.0, fade))
        else:
            for rec in hold_notes:
                _draw_hold_note(rec)
        _draw_drag_rings()
        _draw_tap_stack()
        _flush("notes")

        # 7. judge rings (above the notes) --------------------------------
        ring_r = 0.3125 * unit * scale
        timing = chart.timing
        ring_buckets = self._pe_ring_buckets if st.pe_rings else self._ring_buckets
        cand = ring_buckets.get(int(time_seconds // self._bucket_secs))
        ring_tick = _f32(tick)
        if st.pe_rings:
            ring_ahead = _f32(8.0 / _f32(window_speed))
            ring_behind = _f32(3.0 / _f32(window_speed))
        if rev_floor and not st.pe_rings:
            cand_set = set(cand or ())
            for ci in rev_floor:
                cand_set.update(self._ring_by_canvas.get(ci, ()))
            cand = sorted(cand_set)
        for i in (cand or ()):
            line = chart.lines[i]
            pts = line.points
            if not pts or not line.ring_color:
                continue
            rx = None
            if st.pe_rings:
                ticks = self._pe_ring_ticks[i]
                if len(pts) < 2 or ring_tick < ticks[0] or ring_tick > ticks[-1]:
                    continue
                first, last = pts[0], pts[-1]
                floor0, floor1 = native_floors.get(first.canvas), native_floors.get(last.canvas)
                if floor0 is None or floor1 is None:
                    continue
                f0, f1 = _f32(first.fp), _f32(last.fp)
                floor0, floor1 = _f32(floor0), _f32(floor1)
                if f0 > _f32(floor0 + ring_ahead) and f1 > _f32(floor1 + ring_ahead):
                    continue
                if f0 < _f32(floor0 - ring_behind) and f1 < _f32(floor1 - ring_behind):
                    continue
                idx = max(1, bisect.bisect_left(ticks, ring_tick))
                p, q = pts[idx - 1], pts[idx]
                cp0, cp1 = cpos.get(p.canvas), cpos.get(q.canvas)
                if cp0 is None or cp1 is None:
                    continue
                if p.canvas == q.canvas:
                    floor = native_floors[p.canvas]
                    num = _f32(_f32(floor) - _f32(p.fp))
                    den = _f32(_f32(q.fp) - _f32(p.fp))
                else:
                    # In this projection the judge Y is zero relative to the field.
                    a = _f32(_f32(p.fp) - _f32(native_floors[p.canvas]))
                    b = _f32(_f32(q.fp) - _f32(native_floors[q.canvas]))
                    num, den = -a, _f32(b - a)
                ev = _pe_ring_progress(p.ease, num, den)
                x0 = half_w + p.x * scale * field_w + cp0[0]
                x1 = half_w + q.x * scale * field_w + cp1[0]
                rx = x0 + (x1 - x0) * ev
            elif pts[0].time <= tick <= pts[-1].time:
                idx = bisect.bisect_right(line.times, tick)
                if idx <= 0 or idx >= len(pts):
                    continue
                p, q = pts[idx - 1], pts[idx]
                p_sec = timing.tick_to_seconds(p.time)
                q_sec = timing.tick_to_seconds(q.time)
                if time_seconds < p_sec or time_seconds > q_sec:
                    continue
                span = q_sec - p_sec
                ratio = (time_seconds - p_sec) / span if abs(span) > 1e-12 else 0.0
                ev = ease(p.ease, ratio)
                cp0 = cpos.get(p.canvas)
                cp1 = cpos.get(q.canvas)
                if cp0 is None or cp1 is None:
                    continue
                x0 = half_w + p.x * scale * field_w + cp0[0]
                x1 = half_w + q.x * scale * field_w + cp1[0]
                rx = x0 + (x1 - x0) * ev
            else:
                # 倒流：负速度画布把还没开始/已结束的线扫过判定线时，在穿越点补环。
                if not rev_floor:
                    continue
                for a, b in zip(pts, pts[1:]):
                    floor = rev_floor.get(a.canvas)
                    if floor is None or a.canvas != b.canvas:
                        continue
                    if not (min(a.fp, b.fp) <= floor <= max(a.fp, b.fp)):
                        continue
                    if abs(b.fp - a.fp) <= 1e-9:
                        continue
                    cp = cpos.get(a.canvas)
                    if cp is None:
                        continue
                    ev = ease(a.ease, (floor - a.fp) / (b.fp - a.fp))
                    x0 = half_w + a.x * scale * field_w + cp[0]
                    x1 = half_w + b.x * scale * field_w + cp[0]
                    rx = x0 + (x1 - x0) * ev
                    break
                if rx is None:
                    continue
            # 环色只取 judgeRingColor，不混线色。
            if st.pe_rings:
                red, green, blue, alpha = _pe_ring_rgba(line.ring_color, ring_tick)
            else:
                ring_col = _ring_color_at(line.ring_color, tick)
                if ring_col is None:
                    continue
                red, green, blue, alpha = _rgba(ring_col)
            if alpha <= 0.0:
                continue
            # 520px 以下用贴图环，520→760px 交叉到解析环。
            ring_px = ring_r * 2.0
            blend = (ring_px - 520.0) / 240.0
            blend = 0.0 if blend < 0.0 else (1.0 if blend > 1.0 else blend)
            if blend < 1.0:
                mesh.quad(
                    TEX_RING,
                    rx - ring_r,
                    judge_y - ring_r,
                    rx + ring_r,
                    judge_y + ring_r,
                    (red, green, blue, alpha * (1.0 - blend)),
                    mode=1,
                )
            if blend > 0.0:
                mesh.quad(
                    TEX_RING,
                    rx - ring_r,
                    judge_y - ring_r,
                    rx + ring_r,
                    judge_y + ring_r,
                    (red, green, blue, alpha * blend),
                    mode=3,
                )
        _flush("rings")

        # 8. top / bottom covers ----------------------------------------
        self._draw_cover_band(3.6, True, c0, c0_in)
        self._draw_cover_band(-3.4, False, c0, c0_in)
        _flush("covers")

        # 9. side covers -------------------------------------------------
        self._draw_side(c0, c0_in)
        _flush("sides")

        # 10. hit effects ------------------------------------------------
        _flush("covers")
        lo = max(0, self._note_index_at(time_seconds - HITFX_DURATION - 0.01))
        for i in range(lo, len(chart.notes)):
            note = chart.notes[i]
            if note.start_sec > time_seconds + 1e-6:
                break
            if note.start_sec >= time_seconds - HITFX_DURATION:
                ex = self._hit_x(note, note.tick)
                self._draw_hitfx(note, ex, time_seconds - note.start_sec, tick, effect_color)
        # Holds are looked up by end time; their start may be far outside the
        # effect window (long holds).
        end_times = chart.hold_end_secs
        h_lo = bisect.bisect_left(end_times, time_seconds - HITFX_DURATION)
        h_hi = bisect.bisect_right(end_times, time_seconds)
        for _, note in chart.hold_ends[h_lo:h_hi]:
            ex = self._hit_x(note, note.end_tick)
            self._draw_hitfx(note, ex, time_seconds - note.end_sec, tick, effect_color, tail=True)

        # 11. watermark ---------------------------------------------------
        _flush("hitfx")
        hud_alpha = self._hud_alpha(raw_time)
        # The track/artist/copyright block is the prefab's ``AutoPlay`` panel:
        # normal play (``full`` HUD) does not draw it at all (verified on the
        # 2026-11-25 device recordings).
        if self.settings.show_watermark and st.hud_mode != "full" and hud_alpha > 0.002:
            s, bottom = self._auto_layout()
            # PE sets the HUD color at the transition's endpoints; only HitFX interpolate it.
            hud_theme = theme.transition.inside_theme if theme.transition else theme.active_theme
            hud_color = chart.theme_color(hud_theme, 2)
            self._draw_text(self._text_lines.get("song"), (312.0 - 491.3633 / 2.0) * s,
                            bottom + 5.0 * s, hud_color, "left", hud_alpha)
            self._draw_text(self._text_lines.get("artist"), (236.93 - 341.23 / 2.0) * s,
                            bottom - 65.0 * s, hud_color, "left", hud_alpha)
            # Copyright is not in PE's theme-colored Graphics list.
            self._draw_text(self._text_lines.get("copy"), w - 60.74927 * s, bottom + 3.0 * s,
                            Color(0, 0, 0, 76), "right", hud_alpha)

        mesh.flush(w, h, circle)
        if _split:
            print("section final err", self.ctx.error, flush=True)

        # 12. normal-play HUD (only outside auto) ------------------------
        card = self.card
        card.begin()
        if st.hud_mode == "full" and hud_alpha > 0.002:
            canvas_t = raw_time + st.intro_preroll
            y_off = watch.intro_hud_offset(canvas_t - watch.INTRO_HUD_START) if st.intro else 0.0
            hint_t = canvas_t - watch.INTRO_PAUSE_HINT_START if st.intro else -1.0
            self.hud.prepare(chart)
            self.hud.draw(card, time_seconds, self._watch_accent(tick), hud_alpha,
                          y_off=y_off, hint_t=hint_t)
        # PE's higher-order card Canvas covers the fixed HUD on the way out;
        # the actual HUD deactivation is after the retained landing frame.
        self._draw_watch_cards(intro_t, outro_t)
        card.flush(w, h)

    def _draw_watch_cards(self, intro_t: float, outro_t: float) -> None:
        st = self.settings
        card = self.card
        if 0.0 <= intro_t < watch.INTRO_CONTENT_TOTAL:
            self.watch_card.draw_intro(
                card, intro_t, self._watch_meta(), self._watch_accent(0.0),
                st.cover_path, show_pill=st.hud_mode == "auto",
            )
        if outro_t >= 0.0 and st.outro_start is not None:
            tick = self.chart.timing.seconds_to_tick(max(0.0, st.outro_start))
            accent = self._watch_accent(tick)
            play = st.hud_mode == "full"
            self.watch_card.draw_outro(card, outro_t, accent, st.cover_path, play=play)
            if play:
                self.all_perfect.draw(card, self.watch_card, outro_t, accent, st.cover_path)

    # ------------------------------------------------------------------
    # drawing helpers

    def _draw_cover_band(self, y_world: float, top: bool, c: Color, c_in: Color) -> None:
        """Mobile vertical cover: 1-unit ``side.png`` band + solid fill beyond it.

        ``start = originY - y * unit - unit / 2``; the band is opaque at the
        outer edge and fades towards the judge line.
        """
        w, h = self.width, self.height
        _, unit, origin, _, _ = self.metrics()
        start = origin - y_world * unit - unit * 0.5
        end = start + unit
        mesh = self.mesh
        if top:
            if start > 0.0:
                mesh.quad(TEX_WHITE, 0.0, 0.0, w, start, _rgba(c), _rgba(c_in))
            mesh.quad(
                TEX_SIDE,
                0.0,
                start,
                w,
                end,
                _rgba(c),
                _rgba(c_in),
                mode=1,
                uv=(0.0, 1.0, 1.0, 0.0),
            )
        else:
            if end < h:
                mesh.quad(TEX_WHITE, 0.0, end, w, h, _rgba(c), _rgba(c_in))
            mesh.quad(
                TEX_SIDE,
                0.0,
                start,
                w,
                end,
                _rgba(c),
                _rgba(c_in),
                mode=1,
                uv=(0.0, 0.0, 1.0, 1.0),
            )

    def _draw_side(self, c: Color, c_in: Color) -> None:
        w, h = self.width, self.height
        _, unit, _, _, _ = self.metrics()
        # Stage 5 side textures sit 2.3125 scene units from the centre.
        left = w * 0.5 - 2.3125 * unit - unit * 0.5
        right = w - left - unit
        mesh = self.mesh
        if left > 0.0:
            mesh.quad(TEX_WHITE, 0.0, 0.0, left, h, _rgba(c), _rgba(c_in))
            mesh.quad(TEX_WHITE, w - left, 0.0, w, h, _rgba(c), _rgba(c_in))
        # left: opaque at the outer edge, transparent towards the centre
        mesh.quad4(
            TEX_SIDE,
            ((left, 0.0), (left + unit, 0.0), (left + unit, h), (left, h)),
            ((0.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
            _rgba(c),
            _rgba(c_in),
            mode=1,
        )
        # right
        mesh.quad4(
            TEX_SIDE,
            ((right, 0.0), (right + unit, 0.0), (right + unit, h), (right, h)),
            ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
            _rgba(c),
            _rgba(c_in),
            mode=1,
        )

    def _note_index_at(self, seconds: float) -> int:
        import bisect

        return bisect.bisect_left(self.chart.note_starts, seconds)

    def _note_base_x(self, note: NoteState, cpos: dict, scale: float, field_w: float) -> float:
        line = self.chart.lines[note.line_index]
        p0 = line.points[note.p0]
        p1 = line.points[note.p1]
        cp0 = cpos.get(p0.canvas, (0.0, 0.0))
        cp1 = cpos.get(p1.canvas, (0.0, 0.0))
        width = scale * field_w
        height = self.height * self.metrics()[0] * self.real_speed * scale
        x1 = p0.x * width + cp0[0]
        x2 = p1.x * width + cp1[0]
        y1 = -(p0.fp - cp0[1]) * height
        y2 = -(p1.fp - cp1[1]) * height
        y = -(note.start_floor - cp0[1]) * height
        span = y2 - y1
        progress = (y - y1) / span if span != 0.0 else note.x_progress
        return x1 + (x2 - x1) * ease(p0.ease, progress)

    def _line_x(self, note: NoteState, target_tick: float, cpos: dict, scale: float, field_w: float) -> float:
        line = self.chart.lines[note.line_index]
        i = line.point_index(target_tick)
        p0 = line.points[i]
        p1 = line.points[i + 1] if i + 1 < len(line.points) else p0
        cp0 = cpos.get(p0.canvas, (0.0, 0.0))
        cp1 = cpos.get(p1.canvas, (0.0, 0.0))
        width = scale * field_w
        height = self.height * self.metrics()[0] * self.real_speed * scale
        x1 = p0.x * width + cp0[0]
        x2 = p1.x * width + cp1[0]
        if x1 == x2:
            return x1
        y1 = -(p0.fp - cp0[1]) * height
        y2 = -(p1.fp - cp1[1]) * height
        if y1 == y2:
            span = p1.time - p0.time
            progress = (target_tick - p0.time) / span if span > 0 else 0.0
        else:
            # Intersection with the judge line (y = 0), like the game.
            progress = -y1 / (y2 - y1)
        return x1 + (x2 - x1) * ease(p0.ease, progress)

    def _state_at(self, target_tick: float) -> tuple[dict, float]:
        """Canvas screen positions and camera scale frozen at a tick."""
        chart = self.chart
        st = self.settings
        w = self.width
        sec = chart.timing.tick_to_seconds(target_tick)
        cam_scale = max(0.001, find_value(chart.camera_scale, target_tick)) * st.revelation * st.scale
        cam_x = find_value(chart.camera_x, target_tick)
        _, _, _, _, field_w = self.metrics()
        cpos = {}
        for canvas in chart.canvases:
            cpos[canvas.index] = (
                (canvas.x_at(target_tick) - cam_x) * cam_scale * field_w,
                canvas.floor_at(sec),
            )
        return cpos, cam_scale

    def _hit_x(self, note: NoteState, target_tick: float) -> float:
        cpos, scale = self._state_at(target_tick)
        _, _, _, _, field_w = self.metrics()
        return self.width / 2.0 + self._line_x(note, target_tick, cpos, scale, field_w)

    def _draw_hitfx(
        self,
        note: NoteState,
        x: float,
        elapsed: float,
        tick: float,
        color: Color,
        tail: bool = False,
    ) -> None:
        if elapsed < 0.0 or elapsed > HITFX_DURATION:
            return
        w, h = self.width, self.height
        _, _, _, judge_y, _ = self.metrics()
        mesh = self.mesh
        base_ppu = h / 10.0 * self.settings.scale
        unit = base_ppu * hitfx.PREFAB_SCALE
        judge_tick = note.end_tick if tail else note.tick
        emission = note.index * 2 + (1 if tail else 0)
        col = _rgba(color)

        # Particles and the perfect spray sit below the sprite.
        for p in hitfx.create_particles(judge_tick, emission):
            age = elapsed - p["delay"]
            if age < 0.0 or age >= hitfx.PARTICLE_LIFETIME:
                continue
            progress = age / hitfx.PARTICLE_LIFETIME
            distance = (
                p["start_radius"] + hitfx.particle_travel(age, p["launch_speed"])
            ) * unit
            px = x + distance * p["dx"]
            py = judge_y + distance * p["dy"]
            d = p["diameter"] * unit * hitfx.particle_size(progress)
            alpha = col[3] * hitfx.particle_alpha(progress)
            if d <= 0.05 or alpha <= 0.0:
                continue
            mesh.quad(
                TEX_CIRCLE,
                px - d * 0.5,
                py - d * 0.5,
                px + d * 0.5,
                py + d * 0.5,
                (col[0], col[1], col[2], alpha),
                mode=1,
            )

        if any(ch.start < judge_tick <= ch.end for ch in self.chart.challenges):
            spray_ppu = base_ppu * hitfx.PERFECT_SPRAY_SCALE
            for p in hitfx.create_spray(judge_tick):
                progress = (elapsed - p["delay"]) / hitfx.PERFECT_LIFETIME
                if progress < 0.0 or progress >= 1.0:
                    continue
                travel = hitfx.perfect_sample(progress)
                distance = (
                    p["start_radius"]
                    + p["speed"] * hitfx.PERFECT_LIFETIME * travel
                ) * spray_ppu
                size = hitfx.spray_size(progress) * p["diameter"] * spray_ppu
                alpha = min(1.0, 2.0 * (1.0 - progress)) * col[3]
                radius = max(0.5, size * 0.5)
                if alpha <= 0.0:
                    continue
                px = x + p["x_dir"] * distance
                py = judge_y + p["y_dir"] * distance
                mesh.quad(
                    TEX_CIRCLE,
                    px - radius,
                    py - radius,
                    px + radius,
                    py + radius,
                    (col[0], col[1], col[2], alpha),
                    mode=1,
                )

        # HitFX atlas: frames 1..40, 7 columns, 256 px cells (1792x1536).
        frame = min(hitfx.FRAME_LAST, hitfx.FRAME_FIRST + int(elapsed * hitfx.FPS))
        c = frame % hitfx.ATLAS_COLUMNS
        r = frame // hitfx.ATLAS_COLUMNS
        cell_u = hitfx.ATLAS_FRAME_SIZE / 1792.0
        cell_v = hitfx.ATLAS_FRAME_SIZE / 1536.0
        u0 = c * cell_u
        v0 = r * cell_v
        size = hitfx.SPRITE_WORLD_SIZE * hitfx.PREFAB_SCALE * base_ppu
        mesh.quad(
            TEX_HITFX,
            x - size * 0.5,
            judge_y - size * 0.5,
            x + size * 0.5,
            judge_y + size * 0.5,
            _rgba(color),
            mode=1,
            uv=(u0, v0, u0 + cell_u, v0 + cell_v),
        )
