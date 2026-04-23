from __future__ import annotations

from pathlib import Path

from videoaudar.media import (
    _build_background_mix_filter,
    _effective_background_gain_db,
    detect_scene_boundaries,
    get_audio_stream_count,
    get_media_duration_ms,
    get_video_stream_count,
    render_image_segment,
    run_command,
)


def create_two_scene_video(path: Path) -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=160x90:rate=25:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=160x90:rate=25:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )


def create_test_image(path: Path, size: str = "320x180") -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=gold:size={size}",
            "-frames:v",
            "1",
            str(path),
        ]
    )


def test_effective_background_gain_caps_music_loudness() -> None:
    assert _effective_background_gain_db({"kind": "music", "gain_db": -12.0}) == -18.0
    assert _effective_background_gain_db({"kind": "music", "gain_db": -30.0}) == -30.0
    assert _effective_background_gain_db({"kind": "sfx", "gain_db": -12.0}) == -14.0


def test_detect_scene_boundaries_finds_visual_cut(tmp_path: Path) -> None:
    video_path = tmp_path / "two-scenes.mp4"
    create_two_scene_video(video_path)

    boundaries = detect_scene_boundaries(video_path, threshold=0.2, min_interval_ms=200)

    assert boundaries
    assert any(850 <= boundary <= 1150 for boundary in boundaries)


def test_build_background_mix_filter_ducks_background_under_voice() -> None:
    filter_graph = _build_background_mix_filter(
        [
            {
                "kind": "music",
                "start_ms": 0,
                "duration_ms": 30_000,
                "gain_db": -12.0,
            },
            {
                "kind": "ambience",
                "start_ms": 5_000,
                "duration_ms": 10_000,
                "gain_db": -18.0,
            },
        ]
    )

    assert "volume=-18.00dB" in filter_graph
    assert "sidechaincompress" in filter_graph
    assert "ratio=8" in filter_graph
    assert "makeup=1.5" in filter_graph
    assert "alimiter=limit=0.92" in filter_graph
    assert "amix=inputs=2:normalize=0:dropout_transition=0[bgraw]" in filter_graph
    assert filter_graph.endswith("[aout]")


def test_render_image_segment_matches_audio_duration(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    audio_path = tmp_path / "speech.wav"
    output_path = tmp_path / "segment.mp4"
    create_test_image(image_path)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=24000:duration=1.4",
            str(audio_path),
        ]
    )

    render_image_segment(
        image_path,
        audio_path,
        output_path,
        width=320,
        height=180,
        fps="30/1",
    )

    assert get_video_stream_count(output_path) == 1
    assert get_audio_stream_count(output_path) == 1
    assert abs(get_media_duration_ms(output_path) - get_media_duration_ms(audio_path)) <= 120
