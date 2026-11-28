from __future__ import annotations

import colorsys
import json
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import stable_whisper
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
FPS = 30
NUM_BARS = 32

_FONT_CANDIDATES = {
    True: [  # Bold
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
        ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 0),
        ("/System/Library/Fonts/AppleSDGothicNeo.ttc", 6),
        ("C:/Windows/Fonts/malgunbd.ttf", 0),
    ],
    False: [  # Regular
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1),
        ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
        ("/System/Library/Fonts/AppleSDGothicNeo.ttc", 0),
        ("C:/Windows/Fonts/malgun.ttf", 0),
    ],
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for path, idx in _FONT_CANDIDATES[bold]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"Command failed: {cmd[0]}")
    return res.stdout


def probe_media(path: str) -> dict:
    out = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    data = json.loads(out)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    w, h = (int(v_stream["width"]), int(v_stream["height"])) if v_stream else (1080, 1920)
    if v_stream:
        rot = int(v_stream.get("tags", {}).get("rotate", 0) or 0)
        for sd in v_stream.get("side_data_list", []):
            if "rotation" in sd:
                rot = int(sd["rotation"])
        if abs(rot) in (90, 270):
            w, h = h, w
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return {"width": w, "height": h, "duration": duration, "has_audio": has_audio}


def resolve_size(cover_path: str, aspect_mode: str) -> tuple[int, int]:
    if aspect_mode == "9:16":
        return 1080, 1920
    if aspect_mode == "16:9":
        return 1920, 1080
    if Path(cover_path).suffix.lower() in IMAGE_EXTS:
        with Image.open(cover_path) as img:
            w, h = ImageOps.exif_transpose(img).size
    else:
        info = probe_media(cover_path)
        w, h = info["width"], info["height"]
    scale = min(1.0, 1920 / max(w, h))
    w = max(320, int(w * scale) & ~1)
    h = max(320, int(h * scale) & ~1)
    return w, h


def get_layout(w: int, h: int) -> dict:
    """Compute platform Safe Zone geometry avoiding Reels/Shorts & YouTube UI banners."""
    portrait = h > w
    if portrait:
        # 9:16 Reels/Shorts (1080x1920 -> 64px / 45px): avoid top ~14%, bottom ~25%, right ~14%
        margin_x = int(w * 0.14)
        safe_w = w - 2 * margin_x
        bar_w = int(safe_w * 0.88)
        bar_max_h = int(h * 0.068)
        curr_size = max(28, round(safe_w * 0.0823))
        next_size = max(20, int(curr_size * 0.71))
        next_y = int(h * 0.730 - next_size * 0.60)
        curr_y = int(next_y - (curr_size * 0.62 + next_size * 0.62 + h * 0.012))
        bar_bottom = int(curr_y - curr_size * 0.68 - h * 0.016)
    else:
        # 16:9 YouTube (1920x1080 -> 68px / 48px): avoid bottom ~18% player controls & banner
        margin_x = int(w * 0.10)
        safe_w = w - 2 * margin_x
        bar_w = int(safe_w * 0.45)
        bar_max_h = int(h * 0.085)
        curr_size = max(30, round(h * 0.063))
        next_size = max(20, int(curr_size * 0.71))
        next_y = int(h * 0.805 - next_size * 0.65)
        curr_y = int(next_y - (curr_size * 0.62 + next_size * 0.62 + h * 0.015))
        bar_bottom = int(curr_y - curr_size * 0.68 - h * 0.020)

    roi_x0 = max(0, margin_x - 16)
    roi_x1 = min(w, w - margin_x + 16)
    roi_y0 = max(0, bar_bottom - bar_max_h - 16)
    roi_y1 = min(h, next_y + next_size + 24)
    return {
        "w": w, "h": h, "cx": w // 2, "safe_w": safe_w,
        "bar_w": bar_w, "bar_bottom": bar_bottom, "bar_max_h": bar_max_h,
        "curr_y": curr_y, "next_y": next_y,
        "curr_size": curr_size, "next_size": next_size,
        "roi": (roi_x0, roi_y0, roi_x1, roi_y1),
    }


def _luminance(rgb: tuple[float, float, float]) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def compute_contrast_palette(roi_rgb: np.ndarray) -> dict:
    """Derive a high-contrast complementary color palette from the cover's Safe Zone pixels."""
    mean_rgb = tuple(float(c) / 255.0 for c in roi_rgb.reshape(-1, 3).mean(axis=0))
    lum = _luminance(mean_rgb)
    h, s, _ = colorsys.rgb_to_hsv(*mean_rgb)
    dark_bg = lum < 0.18  # Exact WCAG midpoint where white/black contrast ratios cross (~4.6:1)

    accent_h = (h + 0.5) % 1.0 if s >= 0.10 else (0.12 if dark_bg else 0.60)
    bar_f = colorsys.hsv_to_rgb(accent_h, 0.78 if dark_bg else 0.85, 1.0 if dark_bg else 0.38)
    for _ in range(12):
        bar_lum = _luminance(bar_f)
        if dark_bg and bar_lum < 0.45:
            bar_f = tuple(c + (1.0 - c) * 0.18 for c in bar_f)
        elif not dark_bg and bar_lum > 0.08:
            bar_f = tuple(c * 0.82 for c in bar_f)
        else:
            break

    bar_rgb = tuple(int(np.clip(c * 255, 0, 255)) for c in bar_f)
    if dark_bg:
        text_rgb = tuple(int(255 * 0.88 + c * 0.12) for c in bar_rgb)
        shadow_rgba = (0, 0, 0, 185)
    else:
        text_rgb = tuple(int(14 * 0.84 + c * 0.16) for c in bar_rgb)
        shadow_rgba = (255, 255, 255, 210)

    return {
        "bar_rgb": bar_rgb,
        "text_rgba": (*text_rgb, 255),
        "next_rgba": (*text_rgb, 155),
        "shadow_rgba": shadow_rgba,
        "bar_hex": "#{:02x}{:02x}{:02x}".format(*bar_rgb),
        "text_hex": "#{:02x}{:02x}{:02x}".format(*text_rgb),
    }


def sample_cover_roi(cover_path: str, is_image: bool, w: int, h: int, roi: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = roi
    if is_image:
        with Image.open(cover_path) as img:
            fitted = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (w, h), Image.Resampling.LANCZOS)
            return np.asarray(fitted.crop(roi), dtype=np.uint8)

    info = probe_media(cover_path)
    dur = max(0.5, info["duration"])
    sample_fps = min(2.0, 5.0 / dur)
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
        f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale=64:32,fps={sample_fps:.4f}"
    )
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", cover_path, "-vf", vf, "-frames:v", "5", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n_pix = len(raw) // 3
    return raw[: n_pix * 3].reshape(n_pix, 3)


def extract_audio_wav(audio_video_path: str, wav_path: str) -> float:
    info = probe_media(audio_video_path)
    if not info["has_audio"]:
        raise ValueError("업로드한 음원 영상에 오디오 트랙이 없습니다.")
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", audio_video_path,
        "-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", wav_path,
    ])
    with wave.open(wav_path, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def compute_beat_bars(wav_path: str, total_frames: int, fps: int = FPS, num_bars: int = NUM_BARS) -> np.ndarray:
    """Compute per-frame log-frequency spectrum bars reflecting pitch and volume."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    fft_size = 2048
    hann = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)
    edges = np.geomspace(55.0, 5500.0, num_bars + 1)
    bin_ranges = [
        (max(1, int(np.searchsorted(freqs, edges[i]))), max(int(np.searchsorted(freqs, edges[i])) + 1, int(np.searchsorted(freqs, edges[i + 1]))))
        for i in range(num_bars)
    ]

    bars = np.zeros((total_frames, num_bars), dtype=np.float32)
    padded = np.pad(samples, (fft_size // 2, fft_size // 2))
    for f in range(total_frames):
        center = int((f + 0.5) * sr / fps)
        seg = padded[center : center + fft_size]
        if len(seg) < fft_size:
            seg = np.pad(seg, (0, fft_size - len(seg)))
        mag = np.abs(np.fft.rfft(seg * hann))
        rms = float(np.sqrt(np.mean(seg * seg)))
        for b, (lo, hi) in enumerate(bin_ranges):
            bars[f, b] = np.log1p(float(np.mean(mag[lo:hi])) * 0.9) * (0.65 + min(1.0, rms * 3.5) * 0.55)

    ref = float(np.percentile(bars, 97)) if bars.size else 1.0
    if ref > 1e-6:
        bars = np.clip(bars / ref, 0.0, 1.0)

    # Fast attack, smooth decay for crisp beat motion
    for f in range(1, total_frames):
        prev = bars[f - 1]
        bars[f] = np.where(bars[f] >= prev, 0.72 * bars[f] + 0.28 * prev, np.maximum(bars[f], prev * 0.78))
    return bars


def _detect_language(lines: list[str], language: str) -> str:
    if language and language != "auto":
        return language
    joined = " ".join(lines)
    if re.search(r"[\uac00-\ud7a3]", joined):
        return "ko"
    if re.search(r"[\u3040-\u30ff]", joined):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", joined):
        return "zh"
    return "en"


def align_lyrics(
    wav_path: str,
    lyrics_text: str,
    duration: float,
    model,
    language: str = "auto",
    on_progress: Callable[[float], None] | None = None,
) -> list[tuple[float, float, str]]:
    """Force-align user-provided lyric lines to audio using Whisper (stable-ts)."""
    lines = [line.strip() for line in lyrics_text.splitlines() if line.strip()]
    if not lines:
        return []

    lang = _detect_language(lines, language)

    def _cb(seek: float, total: float):
        if on_progress and total > 0:
            on_progress(min(1.0, seek / total))

    result = model.align(
        wav_path,
        "\n".join(lines),
        language=lang,
        original_split=True,
        only_voice_freq=True,
        verbose=None,
        progress_callback=_cb,
    )

    raw_aligned: list[tuple[float, float, str] | None] = [None] * len(lines)
    if result and len(result.segments) == len(lines):
        prev_s = -1.0
        for i, (seg, line) in enumerate(zip(result.segments, lines)):
            s, e = max(0.0, float(seg.start)), min(duration, float(seg.end))
            if e > s + 0.05 and s > prev_s + 0.05 and s < duration - 0.05:
                raw_aligned[i] = (s, e, line)
                prev_s = s
    elif result and result.segments:
        words = [w for seg in result.segments for w in seg.words if w.end > w.start + 0.01]
        if words:
            total_chars = max(1, sum(len(l) for l in lines))
            cursor = 0
            for i, line in enumerate(lines):
                take = max(1, round(len(words) * len(line) / total_chars))
                chunk = words[cursor : min(len(words), cursor + take)]
                cursor = min(len(words), cursor + take)
                if chunk:
                    raw_aligned[i] = (max(0.0, float(chunk[0].start)), min(duration, float(chunk[-1].end)), line)

    valid_idxs = [i for i, item in enumerate(raw_aligned) if item is not None]
    # If alignment mostly failed (e.g., instrumental/no vocals), distribute evenly by line length
    if len(valid_idxs) * 2 < len(lines):
        valid_idxs = []

    if not valid_idxs:
        weights = [max(1, len(l)) for l in lines]
        total_w = sum(weights)
        out, t = [], 0.0
        for line, wt in zip(lines, weights):
            dt = duration * wt / total_w
            out.append((t, t + dt, line))
            t += dt
        return out

    filled: list[tuple[float, float, str]] = [None] * len(lines)  # type: ignore[list-item]
    for i in valid_idxs:
        filled[i] = raw_aligned[i]  # type: ignore[assignment]

    anchors = [(-1, 0.0, 0.0)] + [(i, filled[i][0], filled[i][1]) for i in valid_idxs] + [(len(lines), duration, duration)]
    for (i0, _, end0), (i1, start1, _) in zip(anchors, anchors[1:]):
        if i1 - i0 <= 1:
            continue
        span_start = end0 if i0 >= 0 else 0.0
        span_end = max(span_start, start1)
        weights = [max(1, len(lines[k])) for k in range(i0 + 1, i1)]
        total_w = sum(weights)
        t = span_start
        for k, wt in zip(range(i0 + 1, i1), weights):
            dt = (span_end - span_start) * wt / total_w
            filled[k] = (t, max(t + 0.1, t + dt), lines[k])
            t += dt
    return filled


def active_lyrics_at(synced: list[tuple[float, float, str]], t: float) -> tuple[str, str]:
    if not synced:
        return "", ""
    if t < synced[0][0]:
        return "", synced[0][2]
    idx = 0
    for i, (start, _, _) in enumerate(synced):
        if start <= t:
            idx = i
        else:
            break
    _, end, curr = synced[idx]
    nxt = synced[idx + 1][2] if idx + 1 < len(synced) else ""
    if t <= end + 0.35:
        return curr, nxt
    if idx + 1 < len(synced) and (synced[idx + 1][0] - end) < 2.5:
        return curr, nxt
    return "", nxt


def _fit_font(draw: ImageDraw.ImageDraw, text: str, base_size: int, max_w: int, bold: bool) -> ImageFont.FreeTypeFont:
    font = _load_font(base_size, bold=bold)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    if tw <= max_w or tw == 0:
        return font
    scaled = max(int(base_size * 0.55), int(base_size * max_w / tw))
    return _load_font(scaled, bold=bold)


def _render_text_layer(
    curr: str, next_text: str, layout: dict, palette: dict
) -> Image.Image:
    x0, y0, x1, y1 = layout["roi"]
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx = layout["cx"] - x0
    max_w = int(layout["safe_w"] * 0.94)
    sr, sg, sb, sa = palette["shadow_rgba"]
    for text, y_abs, base_size, bold, fill in [
        (curr, layout["curr_y"], layout["curr_size"], True, palette["text_rgba"]),
        (next_text, layout["next_y"], layout["next_size"], False, palette["next_rgba"]),
    ]:
        if not text:
            continue
        font = _fit_font(draw, text, base_size, max_w, bold)
        y = y_abs - y0
        r = 2 if bold else 1
        sh = (sr, sg, sb, sa if bold else int(sa * 0.5))
        for dx, dy in [(-r, 0), (r, 0), (0, -r), (0, r), (0, r + 1)]:
            draw.text((cx + dx, y + dy), text, font=font, fill=sh, anchor="mm")
        draw.text((cx, y), text, font=font, fill=fill, anchor="mm")
    return layer


def _draw_bars(layer: Image.Image, bars: np.ndarray, layout: dict, palette: dict) -> None:
    x0, y0, _, _ = layout["roi"]
    draw = ImageDraw.Draw(layer)

    n = len(bars)
    area_w = layout["bar_w"]
    step = area_w / n
    bar_w = max(4, int(step * 0.58))
    start_x = (layout["cx"] - x0) - area_w / 2 + (step - bar_w) / 2
    bottom_y = layout["bar_bottom"] - y0
    max_h = layout["bar_max_h"]
    min_h = max(4, bar_w)

    sr, sg, sb, sa = palette["shadow_rgba"]
    bar_shadow = (sr, sg, sb, int(sa * 0.55))
    bar_fill = (*palette["bar_rgb"], 240)
    radius = bar_w // 2

    for i, val in enumerate(bars):
        bh = int(min_h + float(val) * (max_h - min_h))
        bx0 = int(start_x + i * step)
        by0 = bottom_y - bh
        bx1 = bx0 + bar_w
        draw.rounded_rectangle([bx0, by0 + 2, bx1, bottom_y + 2], radius=radius, fill=bar_shadow)
        draw.rounded_rectangle([bx0, by0, bx1, bottom_y], radius=radius, fill=bar_fill)


def load_whisper_model(model_size: str = "small"):
    return stable_whisper.load_model(model_size)


def generate_music_video(
    audio_video_path: str,
    cover_path: str,
    lyrics_text: str,
    output_path: str,
    aspect_mode: str = "9:16",
    model=None,
    model_size: str = "small",
    language: str = "auto",
    on_status: Callable[[str, float], None] | None = None,
) -> dict:
    """Combine extracted audio + cover visual + adaptive beat bars + synced lyrics."""
    def _report(msg: str, pct: float):
        if on_status:
            on_status(msg, min(1.0, max(0.0, pct)))

    is_image = Path(cover_path).suffix.lower() in IMAGE_EXTS
    w, h = resolve_size(cover_path, aspect_mode)
    layout = get_layout(w, h)
    roi = layout["roi"]
    x0, y0 = roi[0], roi[1]

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "audio.wav")

        _report("음원 영상에서 오디오 추출 중...", 0.05)
        duration = extract_audio_wav(audio_video_path, wav_path)
        total_frames = max(1, int(round(duration * FPS)))

        _report("영상 대비 컬러 분석 중...", 0.12)
        roi_pixels = sample_cover_roi(cover_path, is_image, w, h, roi)
        palette = compute_contrast_palette(roi_pixels)

        _report("비트/음정 스펙트럼 분석 중...", 0.18)
        bars_all = compute_beat_bars(wav_path, total_frames, FPS, NUM_BARS)

        synced = []
        if lyrics_text.strip():
            _report("AI(Whisper)로 가사 싱크 정렬 중...", 0.25)
            whisper_model = model or load_whisper_model(model_size)
            synced = align_lyrics(
                wav_path, lyrics_text, duration, whisper_model, language,
                on_progress=lambda p: _report("AI(Whisper)로 가사 싱크 정렬 중...", 0.25 + 0.30 * p),
            )

        _report("영상 렌더링 및 합성 중...", 0.55)
        base_img = None
        decoder = None
        if is_image:
            with Image.open(cover_path) as img:
                base_img = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (w, h), Image.Resampling.LANCZOS)
        else:
            vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={FPS},format=rgb24"
            decoder = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", cover_path,
                 "-t", f"{duration:.3f}", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )

        encoder = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                "-i", audio_video_path, "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", output_path,
            ],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        frame_bytes = w * h * 3
        last_raw: bytes | None = None
        cached_key: tuple[str, str] | None = None
        cached_text_layer: Image.Image | None = None

        try:
            for f in range(total_frames):
                if is_image:
                    frame = base_img.copy()
                else:
                    raw = decoder.stdout.read(frame_bytes)
                    if len(raw) == frame_bytes:
                        last_raw = raw
                    frame = Image.frombytes("RGB", (w, h), last_raw) if last_raw else Image.new("RGB", (w, h), (0, 0, 0))

                curr, nxt = active_lyrics_at(synced, f / FPS)
                if (curr, nxt) != cached_key:
                    cached_key = (curr, nxt)
                    cached_text_layer = _render_text_layer(curr, nxt, layout, palette)

                overlay = cached_text_layer.copy()
                _draw_bars(overlay, bars_all[f], layout, palette)
                frame.paste(overlay, (x0, y0), overlay)
                encoder.stdin.write(frame.tobytes())

                if f % 15 == 0 or f == total_frames - 1:
                    _report("영상 렌더링 및 합성 중...", 0.55 + 0.43 * (f + 1) / total_frames)
        finally:
            if encoder.stdin:
                encoder.stdin.close()
            enc_err = encoder.stderr.read().decode("utf-8", errors="ignore")
            enc_rc = encoder.wait()
            if decoder:
                if decoder.stdout:
                    decoder.stdout.close()
                decoder.wait()

        if enc_rc != 0:
            raise RuntimeError(f"영상 인코딩 실패: {enc_err}")

    _report("완료!", 1.0)
    return {"size": (w, h), "duration": duration, "palette": palette, "synced": synced}
