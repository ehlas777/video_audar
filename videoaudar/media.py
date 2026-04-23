from __future__ import annotations

import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from .timecode import ms_to_seconds

DEFAULT_OUTPUT_FPS = "30/1"
BACKGROUND_GAIN_CEILINGS_DB = {
    "music": -18.0,
    "ambience": -18.0,
    "sfx": -14.0,
}


def run_command(args: list[str], *, capture_output: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        args,
        check=False,
        text=True,
        capture_output=capture_output,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(args)}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    return completed


def ensure_media_tools() -> None:
    run_command(["ffmpeg", "-version"])
    run_command(["ffprobe", "-version"])


def probe_media(path: Path) -> dict[str, Any]:
    completed = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(completed.stdout)


def get_media_duration_ms(path: Path) -> int:
    payload = probe_media(path)
    format_duration = payload.get("format", {}).get("duration")
    if format_duration not in (None, ""):
        return round(float(format_duration) * 1000)
    stream_durations = [
        float(stream["duration"])
        for stream in payload.get("streams", [])
        if stream.get("duration") not in (None, "")
    ]
    if stream_durations:
        return round(max(stream_durations) * 1000)
    raise RuntimeError(f"Media duration is unavailable for {path}")


def get_video_properties(path: Path) -> dict[str, Any]:
    payload = probe_media(path)
    for stream in payload.get("streams", []):
        if stream.get("codec_type") == "video":
            return {
                "width": int(stream["width"]),
                "height": int(stream["height"]),
                "fps": stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1",
            }
    raise RuntimeError(f"No video stream found in {path}")


def get_audio_stream_count(path: Path) -> int:
    payload = probe_media(path)
    return sum(1 for stream in payload.get("streams", []) if stream.get("codec_type") == "audio")


def get_video_stream_count(path: Path) -> int:
    payload = probe_media(path)
    return sum(1 for stream in payload.get("streams", []) if stream.get("codec_type") == "video")


def fps_to_frame_ms(fps: str) -> int:
    try:
        value = Fraction(fps)
    except (ValueError, ZeroDivisionError):
        return 40
    if value <= 0:
        return 40
    return max(1, round(1000 / float(value)))


def fps_to_float(fps: str) -> float:
    try:
        value = Fraction(fps)
    except (ValueError, ZeroDivisionError):
        return 25.0
    if value <= 0:
        return 25.0
    return float(value)


def extract_audio(input_video: Path, output_audio: Path) -> None:
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_audio),
        ]
    )


def cut_audio_segment(input_audio: Path, start_ms: int, end_ms: int, output_audio: Path) -> None:
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(end_ms) - int(start_ms))
    run_command(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ms_to_seconds(max(0, int(start_ms))):.3f}",
            "-t",
            f"{ms_to_seconds(duration_ms):.3f}",
            "-i",
            str(input_audio),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_audio),
        ]
    )


def detect_silence_boundaries(audio_path: Path, noise: str = "-35dB", min_duration: float = 0.2) -> list[int]:
    completed = run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(audio_path),
            "-af",
            f"silencedetect=noise={noise}:d={min_duration}",
            "-f",
            "null",
            "-",
        ]
    )
    boundaries: list[int] = []
    for line in completed.stderr.splitlines():
        line = line.strip()
        if "silence_start:" in line:
            value = float(line.rsplit("silence_start:", 1)[1].strip())
            boundaries.append(round(value * 1000))
        elif "silence_end:" in line:
            value = float(line.rsplit("silence_end:", 1)[1].split("|", 1)[0].strip())
            boundaries.append(round(value * 1000))
    return sorted(set(boundaries))


def detect_scene_boundaries(input_video: Path, threshold: float = 0.32, min_interval_ms: int = 700) -> list[int]:
    if threshold <= 0:
        return []

    completed = run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(input_video),
            "-filter:v",
            f"select='gt(scene,{threshold:.3f})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    boundaries: list[int] = []
    min_interval_ms = max(0, int(min_interval_ms))
    for line in completed.stderr.splitlines():
        match = re.search(r"pts_time:(\d+(?:\.\d+)?)", line)
        if match is None:
            continue
        boundary_ms = round(float(match.group(1)) * 1000)
        if boundary_ms <= 0:
            continue
        if boundaries and boundary_ms - boundaries[-1] < min_interval_ms:
            continue
        boundaries.append(boundary_ms)
    return boundaries


def cut_video_segment(input_video: Path, start_ms: int, end_ms: int, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_duration_ms = get_media_duration_ms(input_video)
    attempts = [(max(0, start_ms), min(source_duration_ms, max(start_ms + 1, end_ms)))]
    fallback_windows = [250, 500]
    for window_ms in fallback_windows:
        fallback_start = max(0, min(start_ms, source_duration_ms - window_ms))
        fallback_end = source_duration_ms
        candidate = (fallback_start, fallback_end)
        if candidate not in attempts and fallback_end > fallback_start:
            attempts.append(candidate)

    for candidate_start, candidate_end in attempts:
        duration_seconds = ms_to_seconds(max(1, candidate_end - candidate_start))
        run_command(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ms_to_seconds(candidate_start):.3f}",
                "-t",
                f"{duration_seconds:.3f}",
                "-i",
                str(input_video),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(output_path),
            ]
        )
        if get_video_stream_count(output_path) > 0:
            return
    raise RuntimeError(f"Unable to cut a valid video segment for {output_path}")


def cut_video_segment_with_audio(input_video: Path, start_ms: int, end_ms: int, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(end_ms) - int(start_ms))
    run_command(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{ms_to_seconds(max(0, int(start_ms))):.3f}",
            "-t",
            f"{ms_to_seconds(duration_ms):.3f}",
            "-i",
            str(input_video),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )


def retime_and_mux_segment(source_video: Path, tts_audio: Path, output_path: Path, fps: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_duration = get_media_duration_ms(source_video)
    target_duration = get_media_duration_ms(tts_audio)
    if source_duration <= 0 or target_duration <= 0:
        raise RuntimeError("Cannot retime empty media segments")
    stretch_factor = target_duration / source_duration
    filter_graph = (
        f"[0:v]setpts=PTS-STARTPTS,setpts={stretch_factor:.10f}*PTS,fps={fps}[v];"
        "[1:a]aresample=async=0:first_pts=0,asetpts=N/SR/TB[a]"
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(source_video),
            "-i",
            str(tts_audio),
            "-filter_complex",
            filter_graph,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-r",
            fps,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )


def render_image_segment(
    image_path: Path,
    tts_audio: Path,
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_duration_ms = get_media_duration_ms(tts_audio)
    if target_duration_ms <= 0:
        raise RuntimeError("Cannot render an image segment without TTS audio")

    fps_value = fps_to_float(fps)
    frame_count = max(1, round(target_duration_ms * fps_value / 1000.0))
    zoom_step = max(0.00005, 0.08 / frame_count)
    expanded_width = max(width * 2, width + 2)
    expanded_height = max(height * 2, height + 2)
    filter_graph = (
        f"[0:v]scale={expanded_width}:{expanded_height}:force_original_aspect_ratio=increase,"
        f"crop={expanded_width}:{expanded_height},"
        f"zoompan=z='min(zoom+{zoom_step:.8f},1.08)':"
        f"x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':"
        f"d=1:s={width}x{height}:fps={fps_value:.6f},"
        "format=yuv420p[v];"
        "[1:a]aresample=async=0:first_pts=0,asetpts=N/SR/TB[a]"
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-framerate",
            f"{fps_value:.6f}",
            "-i",
            str(image_path),
            "-i",
            str(tts_audio),
            "-filter_complex",
            filter_graph,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-r",
            fps,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )


def concat_segments(segment_paths: list[Path], output_path: Path, fps: str) -> None:
    if not segment_paths:
        raise RuntimeError("No rendered segments to concatenate")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_args = ["ffmpeg", "-y"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for index, path in enumerate(segment_paths):
        ffmpeg_args.extend(["-i", str(path)])
        filter_parts.append(f"[{index}:v:0]setpts=PTS-STARTPTS,fps={fps}[v{index}]")
        filter_parts.append(f"[{index}:a:0]aresample=async=0:first_pts=0,asetpts=N/SR/TB[a{index}]")
        concat_inputs.append(f"[v{index}][a{index}]")
    filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(segment_paths)}:v=1:a=1[v][a]")
    run_command(
        [
            *ffmpeg_args,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-r",
            fps,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(output_path),
        ]
    )


def mix_background_audio(video_input: Path, background_items: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not background_items:
        shutil.copy2(video_input, output_path)
        return

    args = ["ffmpeg", "-y", "-i", str(video_input)]
    filter_graph = _build_background_mix_filter(background_items)

    for index, item in enumerate(background_items, start=1):
        args.extend(["-i", str(item["audio_path"])])
    run_command(
        [
            *args,
            "-filter_complex",
            filter_graph,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )


def _build_background_mix_filter(background_items: list[dict[str, Any]]) -> str:
    filter_parts = ["[0:a]aformat=sample_rates=48000:channel_layouts=stereo[voice]"]
    background_labels: list[str] = []

    for index, item in enumerate(background_items, start=1):
        duration_seconds = max(0.001, int(item["duration_ms"]) / 1000.0)
        gain_db = _effective_background_gain_db(item)
        delay_ms = max(0, int(item["start_ms"]))
        cue_label = f"bg{index}"
        filter_parts.append(
            f"[{index}:a]"
            f"aformat=sample_rates=48000:channel_layouts=stereo,"
            f"apad=pad_dur={duration_seconds:.3f},"
            f"atrim=0:{duration_seconds:.3f},"
            f"volume={gain_db:.2f}dB,"
            f"adelay={delay_ms}:all=1"
            f"[{cue_label}]"
        )
        background_labels.append(f"[{cue_label}]")

    if len(background_labels) == 1:
        filter_parts.append(f"{background_labels[0]}anull[bgraw]")
    else:
        filter_parts.append(
            f"{''.join(background_labels)}amix=inputs={len(background_labels)}:normalize=0:dropout_transition=0[bgraw]"
        )

    # Keep background clearly under the TTS bus and duck it further while speech is active.
    filter_parts.append(
        "[bgraw][voice]sidechaincompress=threshold=0.030:ratio=8:attack=20:release=250:makeup=1.5[bgducked]"
    )
    filter_parts.append("[voice][bgducked]amix=inputs=2:normalize=0:dropout_transition=0,alimiter=limit=0.92[aout]")
    return ";".join(filter_parts)


def _effective_background_gain_db(item: dict[str, Any]) -> float:
    gain_db = float(item["gain_db"])
    kind = str(item.get("kind", "")).strip().lower()
    ceiling = BACKGROUND_GAIN_CEILINGS_DB.get(kind)
    if ceiling is None:
        return gain_db
    return min(gain_db, ceiling)
