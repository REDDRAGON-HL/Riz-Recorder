"""Deterministic offline video export (raw frames -> ffmpeg)."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import threading
import time
from typing import Callable

import glfw
import moderngl
import numpy as np

from ..chart.chart import Chart
from ..render import watch
from ..render.assets import AssetStore
from ..render.renderer import RenderSettings, Renderer
from ..toolchain import CREATE_NO_WINDOW, find_tool
from .audio_mix import SAMPLE_RATE, mix_audio
from .packed420 import Packed420


def _make_context(width: int, height: int):
    if not glfw.init():
        raise RuntimeError("glfw.init failed")
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(64, 64, "rizrec-export", None, None)
    if not win:
        raise RuntimeError("glfw.create_window failed")
    glfw.make_context_current(win)
    ctx = moderngl.create_context(require=330)
    return win, ctx


def _probe_duration(path: str, ffmpeg_dir: str = "") -> float:
    """Length of an audio/video file in seconds (0.0 when unknown)."""
    ffprobe = find_tool("ffprobe", ffmpeg_dir)
    if not ffprobe or not path or not os.path.isfile(path):
        return 0.0
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, check=True,
            creationflags=CREATE_NO_WINDOW,
        ).stdout
        return max(0.0, float(out.strip()))
    except Exception:
        return 0.0


def validate_export_size(width: int, height: int, color_mode: str) -> None:
    if color_mode == "fast" and (width < 2 or height < 2 or width % 2 or height % 2):
        raise ValueError("GPU 快速导出要求宽高为正偶数")


def _encoder_args(encoder: str, crf: int, preset: str) -> list[str]:
    if encoder in ("libx264", "libx265"):
        return ["-preset", preset, "-crf", str(crf)]
    if encoder.endswith("_qsv"):        return ["-preset", "veryfast", "-global_quality", str(crf)]
    if encoder.endswith("_nvenc"):
        return ["-preset", "p5", "-cq", str(crf)]
    if encoder.endswith("_amf"):
        return ["-quality", "speed", "-qp_p", str(crf)]
    return ["-q", str(crf)]


# GLFW and the ffmpeg child are process-global: two exports running in two
# threads (task page + export dialog, or a second click while the first runs)
# used to hang or kill each other's context.  Serialise them instead.
_EXPORT_LOCK = threading.Lock()


class ExportCancelled(Exception):
    pass


def export_video(*args, **kwargs) -> str:
    """Serialised wrapper around :func:`_export_impl`."""
    with _EXPORT_LOCK:
        return _export_impl(*args, **kwargs)


def _export_impl(
    chart: Chart,
    out_path: str,
    assets_root: str,
    audio_path: str | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    speed: float = 6.0,
    revelation: float = 1.0,
    chart_offset: float = 0.0,
    lead_in: float = 0.0,
    start: float = 0.0,
    duration: float | None = None,
    song: str = "",
    artist: str = "",
    bgm_volume: float = 1.0,
    hit_volume: float = 0.55,
    crf: int = 16,
    preset: str = "veryfast",
    encoder: str = "libx264",
    show_watermark: bool = True,
    color_mode: str = "full",
    bitrate: int | None = None,
    ffmpeg_dir: str = "",
    intro: bool = False,
    outro: bool = False,
    intro_preroll: float = watch.INTRO_PREROLL,
    cover_path: str = "",
    hud_mode: str = "auto",
    copyright_text: str = "",
    illustrator: str = "",
    designer: str = "",
    progress: Callable[[str], None] | None = None,
    cancelled: threading.Event | None = None,
    background: bool = False,
) -> str:
    def check_cancelled() -> None:
        if cancelled is not None and cancelled.is_set():
            raise ExportCancelled()

    check_cancelled()
    log = progress or (lambda _msg: None)
    validate_export_size(width, height, color_mode)
    gpu420 = color_mode == "fast"
    pixel_format = "yuv444p" if color_mode == "master" else "yuv420p"
    color_range = "tv" if color_mode == "compat" else "pc"
    bt709 = "in_color_matrix=bt709:out_color_matrix=bt709"
    if not gpu420:
        video_filters = ["-vf", f"vflip,scale=in_range=full:out_range={color_range}:{bt709}:flags=accurate_rnd+full_chroma_int"]
    elif encoder.endswith("_qsv"):
        pixel_format = "nv12"
        video_filters = ["-vf", f"scale=in_range=pc:out_range=pc:{bt709},format=nv12"]
    else:
        video_filters = []
    use_intro = intro and abs(start) < 1e-9
    if use_intro:
        lead_in = intro_preroll
    audio_length = _probe_duration(audio_path, ffmpeg_dir) if audio_path else 0.0
    outro_start = None
    shift = chart.chart_delay + chart_offset
    if outro:
        base = audio_length if audio_length > 0.0 else chart.duration + max(0.0, chart_offset)
        outro_start = watch.natural_outro_start(base, chart.notes_end, shift)
        if outro_start >= start:
            # The game dispatches LevelOver on an update, not between samples.
            offset = lead_in - start
            outro_start = math.ceil((outro_start + offset) * fps - 1e-9) / fps - offset
    segment = chart.duration - start if duration is None else max(0.05, duration)
    tail = watch.outro_duration(hud_mode)
    natural_end = outro_start + tail if outro_start is not None else None
    if natural_end is not None and start > natural_end:
        raise ValueError("开始时间已超过结束动画的终点")
    include_final_pose = (
        natural_end is not None and (duration is None or start + segment >= natural_end)
    )
    if include_final_pose:
        segment = natural_end - start
    total_time = lead_in + segment
    if include_final_pose:
        # Keep the animation's terminal pose as the last sample, without a hold.
        total_frames = max(1, math.ceil(total_time * fps - 1e-9) + 1)
    else:
        total_frames = max(1, int(round(total_time * fps)))
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    log(f"混音: {segment:.2f}s 片段 + {lead_in:.2f}s 前导")
    if use_intro:
        log(f"进场白卡: 前导 {intro_preroll:.2f}s（chart 0 在 {lead_in:.2f}s）")
    if outro_start is not None:
        kind = "退场白卡 + AP" if hud_mode == "full" else "退场白卡"
        log(f"{kind}: chart {outro_start:.2f}s 起，共 {tail:.2f}s")
    sfx_dir = os.path.join(assets_root, "audio")
    if audio_path:
        audio = mix_audio(
            chart,
            audio_path,
            sfx_dir,
            segment,
            start=start,
            lead_in=lead_in,
            bgm_volume=bgm_volume,
            hit_volume=hit_volume,
            chart_offset=chart_offset,
            ffmpeg_dir=ffmpeg_dir,
            outro_start=outro_start,
            hud_mode=hud_mode,
        )
    else:
        audio = mix_audio(
            chart,
            None,
            sfx_dir,
            segment,
            start=start,
            lead_in=lead_in,
            bgm_volume=0.0,
            hit_volume=hit_volume,
            chart_offset=chart_offset,
            ffmpeg_dir=ffmpeg_dir,
            outro_start=outro_start,
            hud_mode=hud_mode,
        )

    check_cancelled()
    ffmpeg = find_tool("ffmpeg", ffmpeg_dir)
    if not ffmpeg:
        raise RuntimeError("找不到 ffmpeg")

    audio_path_tmp = None
    proc = None
    monitor = None
    finished = threading.Event()
    temp_output = None
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p" if gpu420 else "rgb24",
        *(["-color_range", "pc"] if gpu420 else []),
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-f",
        "f32le",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
    ]
    audio_input = len(cmd) + 1
    cmd += [
        "-i",
        "",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        encoder,
        *(["-preset", preset, "-b:v", f"{bitrate}k"] if bitrate else _encoder_args(encoder, 0 if color_mode == "master" else crf, preset)),
        *video_filters,
        "-pix_fmt",
        pixel_format,
        "-color_range",
        color_range,
        *(["-chroma_sample_location", "left"] if gpu420 else []),
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        *(
            ["-c:a", "flac"]
            if color_mode == "master"
            else ["-c:a", "aac", "-b:a", "320k"]
        ),
        # Exact frame count + duration instead of ``-shortest``: the mixed
        # audio is ceil(total_time*sr) long and the video is round(total_time
        # *fps)/fps, so ``-shortest`` could clip the final video frame.  The
        # frame count is the authority here (same rule as the rhythm-parse
        # export: -frames:v N + -t, never let the audio decide the tail).
        "-frames:v",
        str(total_frames),
        "-t",
        f"{total_frames / fps:.6f}",
        "-movflags",
        "+faststart",
        out_abs,
    ]

    try:
        with tempfile.NamedTemporaryFile(prefix="rizrec_audio_", suffix=".f32", delete=False) as tmp:
            audio_path_tmp = tmp.name
            tmp.write(np.ascontiguousarray(audio, dtype="<f4").tobytes())
        cmd[audio_input] = audio_path_tmp
        # Never expose a partially encoded GUI export as a finished MP4.
        if cancelled is not None:
            with tempfile.NamedTemporaryFile(prefix=".rizrec-", suffix=".mp4", dir=out_dir, delete=False) as tmp:
                temp_output = tmp.name
            cmd[-1] = temp_output
        check_cancelled()
        win, ctx = _make_context(width, height)
        assets = AssetStore(ctx, assets_root)
        settings = RenderSettings(
            speed=speed,
            revelation=revelation,
            offset=chart_offset,
            song_name=song or chart.song_name,
            artist=artist,
            show_watermark=show_watermark,
            illustrator=illustrator,
            designer=designer,
            cover_path=cover_path,
            hud_mode=hud_mode,
            copyright_text=copyright_text,
            intro=use_intro,
            outro=outro_start is not None,
            intro_preroll=intro_preroll,
            outro_start=outro_start,
        )
        renderer = Renderer(ctx, chart, assets, width, height, settings)
        renderer.prepare_outro()
        # Keep the same MSAA resolve for RGB and GPU-packed 4:2:0.
        max_samples = int(ctx.info.get("GL_MAX_SAMPLES", 0) or 0)
        samples = 8 if max_samples >= 8 else (4 if max_samples >= 4 else 0)
        if samples:
            target_tex = ctx.texture((width, height), 4, samples=samples)
            target = ctx.framebuffer([target_tex])
            resolve_tex = ctx.texture((width, height), 4)
            resolve = ctx.framebuffer([resolve_tex])
        else:
            target_tex = ctx.texture((width, height), 4)
            target = ctx.framebuffer([target_tex])
            resolve_tex = None
            resolve = None
        target.use()
        ctx.viewport = (0, 0, width, height)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        packed = Packed420(ctx, width, height) if gpu420 else None
        black = None
        source = resolve_tex if samples else target_tex
        read_fbo = resolve if samples else target
        if packed is not None:
            log("回读: GPU BT.709 4:2:0 全范围")

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW | (
                subprocess.BELOW_NORMAL_PRIORITY_CLASS if background and os.name == "nt" else 0
            ),
        )
        if cancelled is not None:
            def _watch_cancel() -> None:
                while not finished.is_set():
                    if cancelled.wait(0.05):
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        return

            monitor = threading.Thread(target=_watch_cancel, daemon=True)
            monitor.start()
        err_chunks: list[bytes] = []

        def _drain() -> None:
            assert proc is not None and proc.stderr is not None
            for chunk in iter(lambda: proc.stderr.read(4096), b""):
                err_chunks.append(chunk)

        threading.Thread(target=_drain, daemon=True).start()
        log(f"编码: {total_frames} 帧 @ {fps}fps, {width}x{height}")
        profile = bool(os.environ.get("RIZREC_EXPORT_PROFILE"))
        t_render = t_read = t_write = 0.0
        started = time.perf_counter()
        last_report = started
        for frame in range(total_frames):
            check_cancelled()
            video_t = frame / fps
            chart_t = video_t - lead_in + start
            if include_final_pose and frame + 1 == total_frames:
                chart_t = natural_end
            if chart_t < 0.0 and not use_intro:
                # Lead-in before the chart: black, unless the watch card runs.
                if black is None:
                    black = packed.black_frame() if packed is not None else bytes(width * height * 3)
                data = black
            else:
                if profile:
                    _t0 = time.perf_counter()
                target.clear(0.0, 0.0, 0.0, 1.0)
                renderer.render(chart_t)
                if samples:
                    ctx.copy_framebuffer(resolve, target)
                if profile:
                    _t1 = time.perf_counter()
                if packed is not None:
                    data = packed.read(source, target)
                else:
                    data = read_fbo.read(components=3)
                if profile:
                    _t2 = time.perf_counter()
                    t_render += _t1 - _t0
                    t_read += _t2 - _t1
            if profile:
                _t3 = time.perf_counter()
            proc.stdin.write(data)
            if profile:
                t_write += time.perf_counter() - _t3

            now = time.perf_counter()
            if now - last_report >= 0.5 or frame + 1 == total_frames:
                done = frame + 1
                rate = done / max(1e-6, now - started)
                eta = (total_frames - done) / max(1e-6, rate)
                log(f"  {done}/{total_frames}  {rate:5.1f} fps  ETA {eta:5.1f}s")
                last_report = now
        if profile:
            log(
                f"  计时: render {t_render:.1f}s  read {t_read:.1f}s  "
                f"write {t_write:.1f}s  (共 {time.perf_counter() - started:.1f}s)"
            )
        proc.stdin.close()
        code = proc.wait()
        check_cancelled()
        err = b"".join(err_chunks).decode("utf-8", "replace")
        if code != 0:
            raise RuntimeError(f"ffmpeg 失败 ({code}): {err[-2000:]}")
        if temp_output is not None:
            os.replace(temp_output, out_abs)
            temp_output = None
        log(f"完成: {os.path.basename(out_abs)}")
        return out_abs
    except OSError:
        check_cancelled()
        raise
    finally:
        finished.set()
        if monitor is not None:
            monitor.join()
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        for path in (audio_path_tmp, temp_output):
            if path is not None:
                for attempt in range(11):
                    try:
                        os.unlink(path)
                        break
                    except PermissionError:
                        # Windows may briefly retain the encoder's file handles after termination.
                        if attempt < 10:
                            time.sleep(0.025)
                    except OSError:
                        break
        glfw.terminate()
