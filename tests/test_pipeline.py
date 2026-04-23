from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

from videoaudar.media import (
    DEFAULT_OUTPUT_FPS,
    concat_segments,
    cut_video_segment,
    get_audio_stream_count,
    get_media_duration_ms,
    get_video_properties,
    get_video_stream_count,
    probe_media,
    retime_and_mux_segment,
    run_command,
)
from videoaudar.models import (
    BackgroundAudioCuePlan,
    CanonicalTranscriptDocument,
    CanonicalTranscriptSegment,
    RawTranscriptDocument,
    RawTranscriptSegment,
    TranslationRecord,
    validate_canonical_payload,
)
from videoaudar.pipeline import DIRTY_ASSET_HASH, PipelineRunner, RunSettings, SOURCE_CONTEXT_VERSION


def write_tone_wav(path: Path, duration_ms: int, frequency: float = 440.0) -> None:
    sample_rate = 24_000
    frame_count = round(sample_rate * duration_ms / 1000)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        for index in range(frame_count):
            value = int(10_000 * math.sin(2 * math.pi * frequency * (index / sample_rate)))
            handle.writeframes(struct.pack("<h", value))


class FakeGeminiService:
    def __init__(self) -> None:
        self.transcribe_calls = 0
        self.tts_calls: list[str] = []

    def transcribe_audio(self, audio_path: Path, model: str) -> RawTranscriptDocument:
        self.transcribe_calls += 1
        return RawTranscriptDocument(
            summary=f"Synthetic sample {self.transcribe_calls}",
            model=model,
            segments=[
                RawTranscriptSegment(
                    speaker="Alice",
                    start_ms=0,
                    end_ms=1800,
                    source_text="Hello world. Nice to meet you!",
                    emotion="happy",
                ),
                RawTranscriptSegment(
                    speaker="Bob",
                    start_ms=1800,
                    end_ms=4000,
                    source_text="Let's begin.",
                    emotion="neutral",
                ),
            ],
        )

    def translate_segments(self, segments_payload, model: str, allowed_tags):
        outputs = []
        for item in segments_payload:
            source_text = item["source_text"]
            if source_text == "Hello world.":
                outputs.append(
                    TranslationRecord(
                        id=item["id"],
                        kk_text="Сәлем, әлем!",
                        lead_tag="amused",
                        extra_tag=None,
                        speaker_hint="narrator",
                    )
                )
            elif source_text == "Nice to meet you!":
                outputs.append(
                    TranslationRecord(
                        id=item["id"],
                        kk_text="Танысқаныма қуаныштымын!",
                        lead_tag="excited",
                        extra_tag="laughs",
                        speaker_hint="girl",
                    )
                )
            else:
                outputs.append(
                    TranslationRecord(
                        id=item["id"],
                        kk_text="Бастайық.",
                        lead_tag="serious",
                        extra_tag=None,
                        speaker_hint="boy",
                    )
                )
        return outputs

    def synthesize_to_file(self, text: str, voice_name: str, model: str, output_path: Path, fallback_voice_names=()) -> str:
        self.tts_calls.append(output_path.stem)
        duration_map = {
            "seg_0001": 1100,
            "seg_0002": 900,
            "seg_0003": 1300,
        }
        write_tone_wav(output_path, duration_map.get(output_path.stem, 1000), frequency=330.0)
        return voice_name

    def plan_background_audio(self, *, summary: str, segments_payload, model: str, max_cues: int):
        if not max_cues:
            return []
        return [
            BackgroundAudioCuePlan(
                kind="music",
                start_ms=0,
                end_ms=1800,
                prompt_en="Gentle instrumental underscore, no vocals.",
                gain_db=-18.0,
            )
        ]

    def generate_background_audio_to_file(self, *, prompt_en: str, kind: str, model: str, output_path: Path) -> None:
        write_tone_wav(output_path, 1800, frequency=220.0)


def create_sample_video(path: Path, *, duration_seconds: int = 4, frequency: int = 1000) -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:sample_rate=48000:duration={duration_seconds}",
            "-shortest",
            "-t",
            str(duration_seconds),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ]
    )


def create_test_image(path: Path, size: str = "320x240") -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=purple:size={size}",
            "-frames:v",
            "1",
            str(path),
        ]
    )


def test_pipeline_smoke_e2e(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    create_sample_video(input_video)

    runner = PipelineRunner(
        settings=RunSettings(),
        gemini_service=FakeGeminiService(),
    )
    document, final_video = runner.run(input_video, output_dir)

    assert len(document.segments) == 2
    assert final_video.exists()

    transcription_payload = json.loads((output_dir / "transcription.json").read_text(encoding="utf-8"))
    validate_canonical_payload(transcription_payload)

    tts_files = sorted((output_dir / "tts").glob("*.wav"))
    source_segments = sorted((output_dir / "segments" / "source").glob("*.mp4"))
    rendered_segments = sorted((output_dir / "segments" / "rendered").glob("*.mp4"))

    assert len(tts_files) == len(source_segments) == len(rendered_segments) == len(document.segments)
    assert all(get_audio_stream_count(path) == 0 for path in source_segments)
    assert all(get_audio_stream_count(path) == 1 for path in rendered_segments)

    for segment in document.segments:
        tts_duration = get_media_duration_ms(output_dir / segment.tts_audio_file)
        rendered_duration = get_media_duration_ms(output_dir / segment.rendered_video_file)
        assert abs(rendered_duration - tts_duration) <= 120

    source_props = get_video_properties(input_video)
    final_props = get_video_properties(final_video)
    assert source_props["width"] == final_props["width"]
    assert source_props["height"] == final_props["height"]
    assert final_props["fps"] == DEFAULT_OUTPUT_FPS


def test_pipeline_preserves_original_segment_boundaries(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    create_sample_video(input_video)

    runner = PipelineRunner(
        settings=RunSettings(),
        gemini_service=FakeGeminiService(),
    )
    document, final_video = runner.run(input_video, output_dir)

    assert final_video.exists()
    assert len(document.segments) == 2
    assert [(segment.start_ms, segment.end_ms) for segment in document.segments] == [
        (0, 1800),
        (1800, 4000),
    ]


def test_pipeline_preserves_long_non_speech_stretches_as_original_audio(tmp_path: Path) -> None:
    class GapGeminiService(FakeGeminiService):
        def transcribe_audio(self, audio_path: Path, model: str) -> RawTranscriptDocument:
            self.transcribe_calls += 1
            return RawTranscriptDocument(
                summary="Gap sample",
                model=model,
                segments=[
                    RawTranscriptSegment(
                        speaker="Alice",
                        start_ms=0,
                        end_ms=500,
                        source_text="Hello.",
                        emotion="happy",
                    ),
                    RawTranscriptSegment(
                        speaker="Bob",
                        start_ms=3500,
                        end_ms=4000,
                        source_text="Bye.",
                        emotion="neutral",
                    ),
                ],
            )

        def translate_segments(self, segments_payload, model: str, allowed_tags):
            return [
                TranslationRecord(
                    id=item["id"],
                    kk_text=f"Line {index}",
                    lead_tag="serious",
                    extra_tag=None,
                    speaker_hint="narrator",
                )
                for index, item in enumerate(segments_payload, start=1)
            ]

    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    create_sample_video(input_video)

    runner = PipelineRunner(
        settings=RunSettings(project_type="movie"),
        gemini_service=GapGeminiService(),
    )
    document, final_video = runner.run(input_video, output_dir)

    assert final_video.exists()
    assert [segment.segment_kind for segment in document.segments] == ["source_video", "original_audio", "source_video"]
    assert document.project_type == "movie"
    assert document.segments[1].tts_audio_file == ""
    assert get_audio_stream_count(output_dir / document.segments[1].rendered_video_file) == 1


def test_pipeline_clears_stale_outputs_when_source_video_changes(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    first_document, _ = runner.run(input_video, output_dir)
    assert service.transcribe_calls == 1
    assert first_document.summary == "Synthetic sample 1"

    create_sample_video(input_video, duration_seconds=2, frequency=600)
    second_document, _ = runner.run(input_video, output_dir)

    assert service.transcribe_calls == 2
    assert second_document.summary == "Synthetic sample 2"

    source_context = json.loads((output_dir / "source_context.json").read_text(encoding="utf-8"))
    assert source_context["cache_version"] == SOURCE_CONTEXT_VERSION
    assert source_context["duration_ms"] == get_media_duration_ms(input_video)


def test_pipeline_smoke_e2e_with_background_audio(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    create_sample_video(input_video)

    runner = PipelineRunner(
        settings=RunSettings(enable_background_audio=True),
        gemini_service=FakeGeminiService(),
    )
    document, final_video = runner.run(input_video, output_dir)

    assert final_video.exists()
    assert len(document.background_cues) == 1
    assert (output_dir / document.background_cues[0].audio_file).exists()
    assert get_audio_stream_count(final_video) == 1
    assert get_video_stream_count(final_video) == 1


def test_resolve_source_span_uses_next_segment_start_boundary() -> None:
    runner = PipelineRunner(settings=RunSettings(), gemini_service=FakeGeminiService())

    source_start, source_end = runner._resolve_source_span(
        segment_start=1_000,
        timeline_end_ms=2_400,
        duration_ms=5_000,
        frame_ms=40,
    )

    assert source_start == 1_000
    assert source_end == 2_400


def test_retime_and_mux_segment_matches_tts_audio_duration(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    tts_audio = tmp_path / "tts.wav"
    rendered = tmp_path / "rendered.mp4"

    create_sample_video(source_video, duration_seconds=2, frequency=1000)
    write_tone_wav(tts_audio, 1_250, frequency=330.0)

    retime_and_mux_segment(source_video, tts_audio, rendered, fps=DEFAULT_OUTPUT_FPS)

    rendered_duration = get_media_duration_ms(rendered)
    tts_duration = get_media_duration_ms(tts_audio)

    assert abs(rendered_duration - tts_duration) <= 120
    assert get_audio_stream_count(rendered) == 1
    assert get_video_stream_count(rendered) == 1


def test_render_segments_recuts_invalid_empty_source_clip(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    document, _ = runner.run(input_video, output_dir)

    last_segment = document.segments[-1]
    bad_source = output_dir / last_segment.source_video_file
    bad_source.write_bytes(
        b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41\x00\x00\x00\x08free"
    )
    rendered = output_dir / last_segment.rendered_video_file
    rendered.unlink(missing_ok=True)

    rerendered = runner._render_segments(
        document=document,
        input_video=input_video,
        output_dir=output_dir,
        duration_ms=get_media_duration_ms(input_video),
        source_fps=get_video_properties(input_video)["fps"],
        render_fps=DEFAULT_OUTPUT_FPS,
        output_width=get_video_properties(input_video)["width"],
        output_height=get_video_properties(input_video)["height"],
        transcription_path=output_dir / "transcription.json",
    )

    assert rerendered.segments[-1].id == last_segment.id
    assert get_audio_stream_count(output_dir / last_segment.rendered_video_file) == 1


def test_cut_video_segment_recovers_tail_clip_at_media_end(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_video = tmp_path / "tail.mp4"
    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    duration_ms = get_media_duration_ms(input_video)

    cut_video_segment(input_video, duration_ms, duration_ms + 1, output_video)

    assert get_video_stream_count(output_video) == 1
    assert get_media_duration_ms(output_video) > 0


def create_delayed_av_segment(path: Path, *, color: str, frequency: int, delay_ms: int = 2000) -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:size=160x90:rate=25:d=1",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:sample_rate=48000:duration=1",
            "-vf",
            f"setpts=PTS+{delay_ms / 1000:.3f}/TB",
            "-af",
            f"asetpts=PTS+{delay_ms / 1000:.3f}/TB",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ]
    )


def test_concat_segments_resets_timestamps_and_outputs_30fps(tmp_path: Path) -> None:
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    output = tmp_path / "final.mp4"
    create_delayed_av_segment(first, color="red", frequency=440)
    create_delayed_av_segment(second, color="blue", frequency=880)

    concat_segments([first, second], output, fps=DEFAULT_OUTPUT_FPS)

    payload = probe_media(output)
    video_stream = next(stream for stream in payload["streams"] if stream.get("codec_type") == "video")
    audio_stream = next(stream for stream in payload["streams"] if stream.get("codec_type") == "audio")
    assert abs(float(video_stream["start_time"])) < 1e-6
    assert abs(float(audio_stream["start_time"])) < 1e-6
    assert get_video_properties(output)["fps"] == DEFAULT_OUTPUT_FPS
    assert get_media_duration_ms(output) < 3000


def test_pipeline_preserves_existing_tts_without_refit(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    document, _ = runner.run(input_video, output_dir)

    first_segment = document.segments[0]
    tts_path = output_dir / first_segment.tts_audio_file
    rendered_path = output_dir / first_segment.rendered_video_file
    write_tone_wav(tts_path, 6000, frequency=330.0)
    rendered_path.unlink(missing_ok=True)

    def synthesize_to_file(*args, **kwargs) -> str:
        raise AssertionError("Existing TTS audio should not be regenerated")

    service.synthesize_to_file = synthesize_to_file  # type: ignore[method-assign]

    rerun_document, _ = runner.run(input_video, output_dir)

    assert rerun_document.segments[0].kk_text == document.segments[0].kk_text
    assert get_media_duration_ms(output_dir / rerun_document.segments[0].tts_audio_file) >= 5900
    assert get_audio_stream_count(output_dir / rerun_document.segments[0].rendered_video_file) == 1


def test_pipeline_reruns_only_selected_segment(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)
    document, _ = runner.run(input_video, output_dir)

    service.tts_calls.clear()
    selected = document.segments[1]
    previous_tts_mtime = (output_dir / selected.tts_audio_file).stat().st_mtime_ns
    previous_other_tts_mtime = (output_dir / document.segments[0].tts_audio_file).stat().st_mtime_ns

    rerun_runner = PipelineRunner(
        settings=RunSettings(segment_ids=(selected.id,)),
        gemini_service=service,
    )
    rerun_runner.run(input_video, output_dir)

    assert service.tts_calls == [selected.id]
    assert (output_dir / selected.tts_audio_file).stat().st_mtime_ns > previous_tts_mtime
    assert (output_dir / document.segments[0].tts_audio_file).stat().st_mtime_ns == previous_other_tts_mtime


def test_pipeline_applies_voice_override_to_selected_segment(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)
    document, _ = runner.run(input_video, output_dir)

    service.tts_calls.clear()
    selected = document.segments[1]
    rerun_runner = PipelineRunner(
        settings=RunSettings(segment_ids=(selected.id,), voice_name="Leda"),
        gemini_service=service,
    )
    rerun_document, _ = rerun_runner.run(input_video, output_dir)

    assert service.tts_calls == [selected.id]
    assert rerun_document.segments[1].voice_name == "Leda"
    assert rerun_document.segments[1].speaker_label.endswith(" - Leda")
    assert rerun_document.segments[0].voice_name == document.segments[0].voice_name


def test_pipeline_selected_segment_does_not_fill_other_missing_tts(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)
    document, _ = runner.run(input_video, output_dir)

    (output_dir / document.segments[1].tts_audio_file).unlink(missing_ok=True)
    (output_dir / document.segments[1].rendered_video_file).unlink(missing_ok=True)
    service.tts_calls.clear()

    rerun_runner = PipelineRunner(
        settings=RunSettings(segment_ids=(document.segments[0].id,), voice_name="Leda"),
        gemini_service=service,
    )
    _, final_video = rerun_runner.run(input_video, output_dir)

    assert service.tts_calls == [document.segments[0].id]
    assert final_video is None


def test_pipeline_renders_generated_image_segment_without_touching_source_clips(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"
    service = FakeGeminiService()

    create_sample_video(input_video, duration_seconds=4, frequency=1000)
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)
    document, _ = runner.run(input_video, output_dir)

    new_segment = CanonicalTranscriptSegment(
        id="seg_0004",
        speaker_id=document.segments[0].speaker_id,
        speaker_label=document.segments[0].speaker_label,
        voice_name=document.segments[0].voice_name,
        speaker_tag=document.segments[0].speaker_tag,
        start_ms=document.duration_ms - 1,
        end_ms=document.duration_ms,
        start_tc=document.segments[-1].end_tc,
        end_tc=document.segments[-1].end_tc,
        source_text="Generated still frame.",
        kk_text="Генерацияланған кадр.",
        emotion_tags=["serious"],
        tts_text="[serious] Генерацияланған кадр.",
        tts_audio_file="tts/seg_0004.wav",
        tts_source_hash=DIRTY_ASSET_HASH,
        source_video_file="",
        segment_kind="generated_image",
        image_prompt="Storyboard frame of a calm narrator scene.",
        image_file="images/seg_0004.png",
        image_source_hash='{"aspect_ratio": "16:9", "image_model": "imagen-3.0-generate-002", "prompt": "Storyboard frame of a calm narrator scene."}',
        rendered_video_file="segments/rendered/seg_0004.mp4",
    )
    create_test_image(output_dir / new_segment.image_file, size="320x240")
    updated_document = CanonicalTranscriptDocument(
        summary=document.summary,
        source_video=document.source_video,
        source_audio=document.source_audio,
        duration_ms=document.duration_ms,
        transcription_model=document.transcription_model,
        translation_model=document.translation_model,
        tts_model=document.tts_model,
        segments=[*document.segments, new_segment],
        background_model=document.background_model,
        background_cues=list(document.background_cues),
        schema_version=document.schema_version,
    )
    updated_document.save(output_dir / "transcription.json")

    service.tts_calls.clear()
    rerun_runner = PipelineRunner(
        settings=RunSettings(segment_ids=(new_segment.id,)),
        gemini_service=service,
    )
    rerun_document, final_video = rerun_runner.run(input_video, output_dir)

    assert service.tts_calls == [new_segment.id]
    assert final_video.exists()
    rendered_path = output_dir / new_segment.rendered_video_file
    assert get_audio_stream_count(rendered_path) == 1
    assert get_video_stream_count(rendered_path) == 1
    assert abs(get_media_duration_ms(rendered_path) - get_media_duration_ms(output_dir / new_segment.tts_audio_file)) <= 120
    assert rerun_document.segments[-1].segment_kind == "generated_image"


def test_runsettings_prefers_gemini_backend_when_gemini_key_is_present(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("VERTEX_API_KEY", "vertex-key")

    settings = RunSettings()

    assert settings.tts_backend == "gemini"


def test_runsettings_falls_back_to_vertex_when_only_vertex_key_is_present(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("VERTEX_API_KEY", "vertex-key")

    settings = RunSettings()

    assert settings.tts_backend == "vertex"


def test_pipeline_resolves_noncanonical_translation_ids(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"

    class NoncanonicalIdService(FakeGeminiService):
        def translate_segments(self, segments_payload, model: str, allowed_tags):
            outputs = super().translate_segments(segments_payload, model, allowed_tags)
            outputs[1].id = "id_0002"
            return outputs

    create_sample_video(input_video)
    runner = PipelineRunner(settings=RunSettings(), gemini_service=NoncanonicalIdService())
    document, _ = runner.run(input_video, output_dir)

    assert len(document.segments) == 2
    assert document.segments[1].kk_text == "Бастайық."


def test_pipeline_preserves_overlong_tts_without_rewrite(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_dir = tmp_path / "out"

    class OverlongTtsGeminiService(FakeGeminiService):
        def transcribe_audio(self, audio_path: Path, model: str) -> RawTranscriptDocument:
            self.transcribe_calls += 1
            return RawTranscriptDocument(
                summary="Overlong sample",
                model=model,
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=1600,
                        source_text="This line needs to be tightened for dubbing.",
                        emotion="neutral",
                    )
                ],
            )

        def translate_segments(self, segments_payload, model: str, allowed_tags):
            return [
                TranslationRecord(
                    id=segments_payload[0]["id"],
                    kk_text="Бұл дубляжға тым ұзақ сөйлем, сондықтан оны қысқарту керек.",
                    lead_tag="serious",
                    extra_tag=None,
                    speaker_hint="narrator",
                )
            ]

        def synthesize_to_file(self, text: str, voice_name: str, model: str, output_path: Path, fallback_voice_names=()) -> str:
            self.tts_calls.append(output_path.stem)
            write_tone_wav(output_path, 2600, frequency=330.0)
            return voice_name

        def rewrite_tts_for_duration(
            self,
            *,
            source_text: str,
            current_kk_text: str,
            target_ms: int,
            max_words: int,
            max_chars: int,
            model: str,
        ) -> str:
            raise AssertionError("TTS text should not be rewritten")

    create_sample_video(input_video, duration_seconds=2, frequency=1000)
    service = OverlongTtsGeminiService()
    runner = PipelineRunner(settings=RunSettings(), gemini_service=service)

    document, _ = runner.run(input_video, output_dir)
    segment = document.segments[0]
    actual_tts_duration = get_media_duration_ms(output_dir / segment.tts_audio_file)
    rendered_duration = get_media_duration_ms(output_dir / segment.rendered_video_file)

    assert service.tts_calls == ["seg_0001"]
    assert segment.kk_text == "Бұл дубляжға тым ұзақ сөйлем, сондықтан оны қысқарту керек."
    assert segment.tts_text == "[serious] Бұл дубляжға тым ұзақ сөйлем, сондықтан оны қысқарту керек."
    assert actual_tts_duration >= 2500
    assert abs(rendered_duration - actual_tts_duration) <= 120
