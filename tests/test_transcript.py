from __future__ import annotations

from pathlib import Path

import pytest

from videoaudar.cli import _validate_input_video
from videoaudar.models import RawTranscriptDocument, RawTranscriptSegment
from videoaudar.transcript import (
    apply_translations,
    build_canonical_document,
    build_emotion_tags,
    build_tts_text,
    inject_long_non_speech_segments,
    sanitize_segments,
    split_multisentence_segment,
)


def test_split_multisentence_segment_splits_and_preserves_range() -> None:
    segment = RawTranscriptSegment(
        speaker="Alice",
        start_ms=0,
        end_ms=2000,
        source_text="Hello there. Nice to meet you!",
        emotion="happy",
    )

    parts = split_multisentence_segment(segment)

    assert len(parts) == 2
    assert parts[0].source_text == "Hello there."
    assert parts[1].source_text == "Nice to meet you!"
    assert parts[0].start_ms == 0
    assert parts[-1].end_ms == 2000
    assert parts[0].end_ms == parts[1].start_ms


def test_sanitize_segments_preserves_raw_boundaries_without_snapping() -> None:
    segments = [
        RawTranscriptSegment("Alice", 980, 2050, "First line.", "happy"),
        RawTranscriptSegment("Bob", 2051, 2960, "Second line.", "neutral"),
    ]

    sanitized = sanitize_segments(segments, duration_ms=4000)

    assert [(segment.start_ms, segment.end_ms) for segment in sanitized] == [
        (980, 2050),
        (2051, 2960),
    ]


def test_sanitize_segments_drops_trailing_segment_at_media_end() -> None:
    segments = [
        RawTranscriptSegment("Alice", 0, 1000, "First line.", "happy"),
        RawTranscriptSegment("Bob", 1000, 1001, "Impossible tail.", "neutral"),
    ]

    sanitized = sanitize_segments(segments, duration_ms=1000)

    assert len(sanitized) == 1
    assert sanitized[0].source_text == "First line."


def test_sanitize_segments_clamps_overflowing_suffix_without_redistribution() -> None:
    segments = [
        RawTranscriptSegment("Alice", 0, 1000, "A", "neutral"),
        RawTranscriptSegment("Alice", 1000, 2000, "B", "neutral"),
        RawTranscriptSegment("Alice", 2000, 9000, "C", "neutral"),
        RawTranscriptSegment("Alice", 9000, 10000, "D", "neutral"),
        RawTranscriptSegment("Alice", 10000, 11000, "E", "neutral"),
    ]

    sanitized = sanitize_segments(segments, duration_ms=8000)

    assert [(segment.start_ms, segment.end_ms) for segment in sanitized] == [
        (0, 1000),
        (1000, 2000),
        (2000, 8000),
    ]


def test_inject_long_non_speech_segments_creates_original_audio_ranges() -> None:
    segments = [
        RawTranscriptSegment("spk_1", 1000, 2000, "Hello.", "neutral"),
        RawTranscriptSegment("spk_2", 6000, 7000, "Bye.", "neutral"),
    ]

    output = inject_long_non_speech_segments(
        segments,
        range_start_ms=0,
        range_end_ms=10000,
    )

    assert [(segment.segment_kind, segment.start_ms, segment.end_ms) for segment in output] == [
        ("speech", 1000, 2000),
        ("original_audio", 2000, 6000),
        ("speech", 6000, 7000),
        ("original_audio", 7000, 10000),
    ]


def test_build_canonical_document_assigns_stable_voice_mapping(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    source_audio = output_dir / "audio" / "source.wav"
    source_audio.parent.mkdir()
    input_video.write_bytes(b"video")
    source_audio.write_bytes(b"audio")

    raw_document = RawTranscriptDocument(
        summary="summary",
        model="gemini-3-flash-preview",
        segments=[
            RawTranscriptSegment("Alice", 0, 1000, "One.", "happy"),
            RawTranscriptSegment("Bob", 1000, 2000, "Two.", "neutral"),
            RawTranscriptSegment("Alice", 2000, 3000, "Three.", "sad"),
        ],
    )

    document = build_canonical_document(
        raw_document=raw_document,
        duration_ms=3000,
        source_video=input_video,
        source_audio=source_audio,
        output_dir=output_dir,
        transcription_model="gemini-3-flash-preview",
        translation_model="gemini-3-flash-preview",
        tts_model="gemini-3.1-flash-tts-preview",
        voice_cycle=("Zephyr", "Puck"),
    )

    assert [segment.voice_name for segment in document.segments] == ["Zephyr", "Puck", "Zephyr"]
    assert [segment.speaker_id for segment in document.segments] == ["speaker_1", "speaker_2", "speaker_1"]
    assert document.segments[0].speaker_label == "Speaker 1 - Zephyr"


def test_build_canonical_document_keeps_original_audio_and_gendered_voices(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    source_audio = output_dir / "audio" / "source.wav"
    source_audio.parent.mkdir()
    input_video.write_bytes(b"video")
    source_audio.write_bytes(b"audio")

    raw_document = RawTranscriptDocument(
        summary="summary",
        model="gemini-3-flash-preview",
        segments=[
            RawTranscriptSegment("original_audio", 0, 1500, "", "neutral", segment_kind="original_audio"),
            RawTranscriptSegment("Male lead", 1500, 2600, "One.", "neutral", speaker_gender="male"),
            RawTranscriptSegment("Female lead", 2600, 3600, "Two.", "happy", speaker_gender="female"),
        ],
    )

    document = build_canonical_document(
        raw_document=raw_document,
        duration_ms=3600,
        source_video=input_video,
        source_audio=source_audio,
        output_dir=output_dir,
        transcription_model="gemini-3-flash-preview",
        translation_model="gemini-3-flash-preview",
        tts_model="gemini-3.1-flash-tts-preview",
        voice_cycle=("Zephyr", "Puck", "Kore", "Aoede"),
        project_type="movie",
    )

    assert document.project_type == "movie"
    assert document.segments[0].segment_kind == "original_audio"
    assert document.segments[0].voice_name == ""
    assert document.segments[1].speaker_gender == "male"
    assert document.segments[1].voice_name == "Puck"
    assert document.segments[2].speaker_gender == "female"
    assert document.segments[2].voice_name == "Zephyr"


def test_build_tts_text_uses_inline_tags() -> None:
    tags = build_emotion_tags("happy", "amused", "laughs")
    text = build_tts_text("Бұл тамаша идея!", tags)

    assert tags == ["amused", "laughs"]
    assert text == "[amused] Бұл тамаша идея! [laughs]"


def test_apply_translations_reassigns_semantic_speakers(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    source_audio = output_dir / "audio" / "source.wav"
    source_audio.parent.mkdir()
    input_video.write_bytes(b"video")
    source_audio.write_bytes(b"audio")

    raw_document = RawTranscriptDocument(
        summary="story",
        model="gemini-3-flash-preview",
        segments=[
            RawTranscriptSegment("Narrator", 0, 1000, "The girl looked up.", "neutral"),
            RawTranscriptSegment("Narrator", 1000, 2000, "The girl said: \"Thank you.\"", "happy"),
            RawTranscriptSegment("Narrator", 2000, 3000, "John asked a question.", "neutral"),
        ],
    )
    document = build_canonical_document(
        raw_document=raw_document,
        duration_ms=3000,
        source_video=input_video,
        source_audio=source_audio,
        output_dir=output_dir,
        transcription_model="gemini-3-flash-preview",
        translation_model="gemini-3-flash-preview",
        tts_model="gemini-3.1-flash-tts-preview",
        voice_cycle=("Zephyr", "Puck", "Kore"),
    )

    translated = apply_translations(
        document,
        {
            "seg_0001": ("Қыз жоғары қарады.", ["serious"], "narrator"),
            "seg_0002": ("Қыз: «Рақмет», – деді.", ["amused"], "girl"),
            "seg_0003": ("Джон сұрақ қойды.", ["curious"], "john"),
        },
        voice_cycle=("Zephyr", "Puck", "Kore"),
    )

    assert [segment.speaker_tag for segment in translated.segments] == ["narrator", "girl", "john"]
    assert [segment.voice_name for segment in translated.segments] == ["Zephyr", "Puck", "Kore"]
    assert translated.segments[1].tts_text == "[amused] Қыз: «Рақмет», – деді."


def test_validate_input_video_rejects_placeholder_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception) as error:
        _validate_input_video(Path("INPUT.mp4"))

    assert "Replace placeholder input name" in str(error.value)


def test_validate_input_video_allows_existing_placeholder_filename(tmp_path: Path) -> None:
    path = tmp_path / "input.mp4"
    path.write_bytes(b"video")

    resolved = _validate_input_video(path)

    assert resolved == path
