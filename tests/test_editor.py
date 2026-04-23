from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from videoaudar.editor import EditorProjectService
from videoaudar.models import (
    CanonicalTranscriptDocument,
    CanonicalTranscriptSegment,
    RawTranscriptDocument,
    RawTranscriptSegment,
    TranslationRecord,
)
from videoaudar.pipeline import RunSettings
from videoaudar.timecode import ms_to_tc


def test_project_payload_without_selected_video(tmp_path) -> None:
    service = EditorProjectService(
        input_video=None,
        output_dir=tmp_path / "workspace",
        settings=RunSettings(),
    )

    payload = service.project_payload()

    assert payload["ready"] is False
    assert payload["title"] == "Select a video"
    assert payload["segments"] == []
    assert payload["inputVideo"] == ""
    assert payload["config"]["hasGeminiApiKey"] is False


def test_update_config_saves_gemini_api_key_locally(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("VERTEX_API_KEY", raising=False)
    workspace = tmp_path / "workspace"
    service = EditorProjectService(
        input_video=None,
        output_dir=workspace,
        settings=RunSettings(),
    )

    payload = service.update_config({"geminiApiKey": "abcd1234wxyz", "vertexApiKey": "vertex9876key"})

    assert payload["hasGeminiApiKey"] is True
    assert payload["geminiApiKeyMask"] == "abcd...wxyz"
    assert payload["hasVertexApiKey"] is True
    assert payload["vertexApiKeyMask"] == "vert...6key"
    config_path = workspace / "editor-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["gemini_api_key"] == "abcd1234wxyz"
    assert config["vertex_api_key"] == "vertex9876key"


def test_service_restores_last_project_from_local_config(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    input_video = tmp_path / "sample.mp4"
    project_output = workspace / "projects" / "sample-1234"
    workspace.mkdir(parents=True)
    input_video.write_bytes(b"video")
    (workspace / "editor-config.json").write_text(
        json.dumps(
            {
                "last_project": {
                    "input_video": str(input_video),
                    "output_dir": str(project_output),
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    service = EditorProjectService(
        input_video=None,
        output_dir=workspace,
        settings=RunSettings(),
    )

    assert service.has_project is True
    assert service.input_video == input_video.resolve()
    assert service.output_dir == project_output.resolve()


def test_service_discovers_last_project_when_config_has_no_last_project(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    uploads = workspace / "uploads"
    project_output = workspace / "projects" / "sample-1234"
    uploads.mkdir(parents=True)
    project_output.mkdir(parents=True)
    input_video = uploads / "sample-1234.mp4"
    input_video.write_bytes(b"video")
    (workspace / "editor-config.json").write_text(
        json.dumps({"gemini_api_key": "test-key"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (project_output / "transcription.json").write_text(
        json.dumps({"source_video": "../../uploads/sample-1234.mp4"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    service = EditorProjectService(
        input_video=None,
        output_dir=workspace,
        settings=RunSettings(),
    )

    assert service.has_project is True
    assert service.input_video == input_video.resolve()
    assert service.output_dir == project_output.resolve()


def test_select_uploaded_video_persists_movie_profile(tmp_path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    service = EditorProjectService(
        input_video=None,
        output_dir=workspace,
        settings=RunSettings(),
    )
    document = CanonicalTranscriptDocument(
        summary="Movie summary",
        source_video="../../uploads/sample-1234.mp4",
        source_audio="audio/source.wav",
        duration_ms=1000,
        transcription_model="transcribe-model",
        translation_model="translate-model",
        tts_model="tts-model",
        project_type="movie",
        segments=[],
    )
    monkeypatch.setattr(service, "ensure_project", lambda: document)
    monkeypatch.setattr(service, "load_document", lambda: document)
    monkeypatch.setattr(
        service,
        "_serialize_project",
        lambda loaded: {
            "ready": True,
            "title": "Loaded",
            "segments": [],
            "projectType": service._project_type,
        },
    )

    payload = service.select_uploaded_video("sample.mp4", io.BytesIO(b"video"), project_type="movie")

    config = json.loads((workspace / "editor-config.json").read_text(encoding="utf-8"))
    assert payload["projectType"] == "movie"
    assert config["last_project"]["project_type"] == "movie"


def test_continue_transcription_appends_without_overwriting_existing_edits(tmp_path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    project_output = tmp_path / "project"
    project_output.mkdir()
    transcription_path = project_output / "transcription.json"
    raw_path = project_output / "transcription.source.json"
    audio_path = project_output / "audio" / "source.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"audio")

    document = CanonicalTranscriptDocument(
        summary="Edited summary",
        source_video="../input.mp4",
        source_audio="audio/source.wav",
        duration_ms=4000,
        transcription_model="transcribe-model",
        translation_model="translate-model",
        tts_model="tts-model",
        segments=[
            CanonicalTranscriptSegment(
                id="seg_0001",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - CustomVoice",
                voice_name="CustomVoice",
                speaker_tag="narrator",
                start_ms=0,
                end_ms=1500,
                start_tc=ms_to_tc(0),
                end_tc=ms_to_tc(1500),
                source_text="Edited source",
                kk_text="Түзетілген мәтін",
                emotion_tags=["serious"],
                tts_text="[serious] Түзетілген мәтін",
                tts_audio_file="tts/seg_0001.wav",
                source_video_file="segments/source/seg_0001.mp4",
                rendered_video_file="segments/rendered/seg_0001.mp4",
            )
        ],
    )
    document.save(transcription_path)
    raw_path.write_text(
        json.dumps(
            RawTranscriptDocument(
                summary="Raw summary",
                model="transcribe-model",
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=1500,
                        source_text="Original source",
                        emotion="neutral",
                    )
                ],
            ).to_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    service = EditorProjectService(
        input_video=input_video,
        output_dir=project_output,
        settings=RunSettings(),
    )

    calls: dict[str, object] = {}

    class FakeGeminiService:
        def transcribe_audio(self, audio_path, model):
            calls["transcribe_audio"] = str(audio_path)
            return RawTranscriptDocument(
                summary="Tail summary",
                model=model,
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=1200,
                        source_text="Tail source",
                        emotion="neutral",
                    )
                ],
            )

        def translate_segments(self, segments_payload, model, allowed_tags):
            calls["segments_payload"] = segments_payload
            return [
                TranslationRecord(
                    id=segments_payload[0]["id"],
                    kk_text="Жалғасуы",
                    lead_tag="serious",
                    extra_tag=None,
                    speaker_hint="narrator",
                )
            ]

    fake_service = FakeGeminiService()
    fake_runner = SimpleNamespace(
        prepare_project=lambda input_video, output_dir: SimpleNamespace(
            video_props={"width": 1920, "height": 1080},
            document=document,
            audio_path=audio_path,
            raw_transcription_path=raw_path,
        ),
        _service=lambda: fake_service,
        _resolve_translation_segment_id=lambda record_id, raw_by_id: record_id,
    )
    monkeypatch.setattr(service, "_runner", lambda **overrides: fake_runner)

    cut_calls: list[tuple[int, int]] = []

    def fake_cut_audio_segment(input_audio, start_ms, end_ms, output_audio) -> None:
        cut_calls.append((start_ms, end_ms))
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"tail")

    monkeypatch.setattr("videoaudar.editor.cut_audio_segment", fake_cut_audio_segment)

    payload = service.continue_transcription()

    assert cut_calls == [(1500, 4000)]
    assert payload["lastAddedSegmentId"] == "seg_0002"
    assert payload["segments"][0]["sourceText"] == "Edited source"
    assert payload["segments"][0]["kkText"] == "Түзетілген мәтін"
    assert payload["segments"][1]["sourceText"] == "Tail source"
    assert payload["segments"][1]["kkText"] == "Жалғасуы"
    assert payload["segments"][1]["speakerId"] == "speaker_1"
    assert payload["segments"][1]["voiceName"] == "CustomVoice"
    assert payload["remainingTranscriptionMs"] == 1300
    assert calls["segments_payload"][0]["previous_source_text"] == "Edited source"

    saved_document = CanonicalTranscriptDocument.load(transcription_path)
    assert [segment.id for segment in saved_document.segments] == ["seg_0001", "seg_0002"]
    assert saved_document.segments[0].source_text == "Edited source"
    assert saved_document.segments[1].tts_text == "[serious] Жалғасуы"

    saved_raw = RawTranscriptDocument.from_dict(json.loads(raw_path.read_text(encoding="utf-8")))
    assert [segment.source_text for segment in saved_raw.segments] == ["Original source", "Tail source"]


def test_continue_transcription_rejects_when_transcript_already_reaches_video_end(tmp_path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    project_output = tmp_path / "project"
    project_output.mkdir()
    transcription_path = project_output / "transcription.json"

    document = CanonicalTranscriptDocument(
        summary="Done",
        source_video="../input.mp4",
        source_audio="audio/source.wav",
        duration_ms=2000,
        transcription_model="transcribe-model",
        translation_model="translate-model",
        tts_model="tts-model",
        segments=[
            CanonicalTranscriptSegment(
                id="seg_0001",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - Zephyr",
                voice_name="Zephyr",
                speaker_tag="narrator",
                start_ms=0,
                end_ms=2000,
                start_tc=ms_to_tc(0),
                end_tc=ms_to_tc(2000),
                source_text="Full coverage",
                kk_text="Толық",
                emotion_tags=["serious"],
                tts_text="[serious] Толық",
                tts_audio_file="tts/seg_0001.wav",
                source_video_file="segments/source/seg_0001.mp4",
                rendered_video_file="segments/rendered/seg_0001.mp4",
            )
        ],
    )
    document.save(transcription_path)

    service = EditorProjectService(
        input_video=input_video,
        output_dir=project_output,
        settings=RunSettings(),
    )
    fake_runner = SimpleNamespace(
        prepare_project=lambda input_video, output_dir: SimpleNamespace(
            video_props={"width": 1280, "height": 720},
            document=document,
            audio_path=project_output / "audio" / "source.wav",
            raw_transcription_path=project_output / "transcription.source.json",
        )
    )
    monkeypatch.setattr(service, "_runner", lambda **overrides: fake_runner)

    with pytest.raises(RuntimeError, match="already reaches the end"):
        service.continue_transcription()


def test_retranscribe_tail_preserves_prefix_and_rebuilds_selected_tail(tmp_path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    project_output = tmp_path / "project"
    project_output.mkdir()
    transcription_path = project_output / "transcription.json"
    raw_path = project_output / "transcription.source.json"
    audio_path = project_output / "audio" / "source.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"audio")

    document = CanonicalTranscriptDocument(
        summary="Summary",
        source_video="../input.mp4",
        source_audio="audio/source.wav",
        duration_ms=5000,
        transcription_model="transcribe-model",
        translation_model="translate-model",
        tts_model="tts-model",
        segments=[
            CanonicalTranscriptSegment(
                id="seg_0001",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - Zephyr",
                voice_name="Zephyr",
                speaker_tag="narrator",
                start_ms=0,
                end_ms=1000,
                start_tc=ms_to_tc(0),
                end_tc=ms_to_tc(1000),
                source_text="Keep me",
                kk_text="Мені сақта",
                emotion_tags=["serious"],
                tts_text="[serious] Мені сақта",
                tts_audio_file="tts/seg_0001.wav",
                source_video_file="segments/source/seg_0001.mp4",
                rendered_video_file="segments/rendered/seg_0001.mp4",
            ),
            CanonicalTranscriptSegment(
                id="seg_0002",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - Zephyr",
                voice_name="Zephyr",
                speaker_tag="narrator",
                start_ms=1000,
                end_ms=3000,
                start_tc=ms_to_tc(1000),
                end_tc=ms_to_tc(3000),
                source_text="Replace me",
                kk_text="Мені ауыстыр",
                emotion_tags=["serious"],
                tts_text="[serious] Мені ауыстыр",
                tts_audio_file="tts/seg_0002.wav",
                source_video_file="segments/source/seg_0002.mp4",
                rendered_video_file="segments/rendered/seg_0002.mp4",
            ),
            CanonicalTranscriptSegment(
                id="seg_0003",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - Zephyr",
                voice_name="Zephyr",
                speaker_tag="narrator",
                start_ms=3000,
                end_ms=5000,
                start_tc=ms_to_tc(3000),
                end_tc=ms_to_tc(5000),
                source_text="Replace me too",
                kk_text="Мені де ауыстыр",
                emotion_tags=["sad"],
                tts_text="[sad] Мені де ауыстыр",
                tts_audio_file="tts/seg_0003.wav",
                source_video_file="segments/source/seg_0003.mp4",
                rendered_video_file="segments/rendered/seg_0003.mp4",
            ),
        ],
    )
    document.save(transcription_path)
    raw_path.write_text(
        json.dumps(
            RawTranscriptDocument(
                summary="Raw summary",
                model="transcribe-model",
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=1000,
                        source_text="Keep me raw",
                        emotion="neutral",
                    ),
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=1000,
                        end_ms=3000,
                        source_text="Replace me raw",
                        emotion="neutral",
                    ),
                ],
            ).to_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for relative in ("tts/seg_0002.wav", "segments/source/seg_0002.mp4", "segments/rendered/seg_0002.mp4"):
        path = project_output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stale")

    service = EditorProjectService(
        input_video=input_video,
        output_dir=project_output,
        settings=RunSettings(),
    )

    class FakeGeminiService:
        def transcribe_audio(self, audio_path, model):
            return RawTranscriptDocument(
                summary="New tail",
                model=model,
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=1500,
                        source_text="Fresh tail 1",
                        emotion="neutral",
                    ),
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=1500,
                        end_ms=4000,
                        source_text="Fresh tail 2",
                        emotion="sad",
                    ),
                ],
            )

        def translate_segments(self, segments_payload, model, allowed_tags):
            return [
                TranslationRecord(
                    id=segments_payload[0]["id"],
                    kk_text="Жаңа tail 1",
                    lead_tag="serious",
                    extra_tag=None,
                    speaker_hint="narrator",
                ),
                TranslationRecord(
                    id=segments_payload[1]["id"],
                    kk_text="Жаңа tail 2",
                    lead_tag="sad",
                    extra_tag=None,
                    speaker_hint="narrator",
                ),
            ]

    fake_service = FakeGeminiService()
    fake_runner = SimpleNamespace(
        prepare_project=lambda input_video, output_dir: SimpleNamespace(
            video_props={"width": 1920, "height": 1080},
            document=document,
            audio_path=audio_path,
            raw_transcription_path=raw_path,
        ),
        _service=lambda: fake_service,
        _resolve_translation_segment_id=lambda record_id, raw_by_id: record_id,
    )
    monkeypatch.setattr(service, "_runner", lambda **overrides: fake_runner)
    monkeypatch.setattr(
        "videoaudar.editor.cut_audio_segment",
        lambda input_audio, start_ms, end_ms, output_audio: output_audio.write_bytes(b"tail"),
    )

    payload = service.retranscribe_tail("seg_0002")

    assert [segment["id"] for segment in payload["segments"]] == ["seg_0001", "seg_0002", "seg_0003"]
    assert payload["segments"][0]["sourceText"] == "Keep me"
    assert payload["segments"][1]["sourceText"] == "Fresh tail 1"
    assert payload["segments"][2]["sourceText"] == "Fresh tail 2"
    assert payload["segments"][1]["ttsDirty"] is True
    assert not (project_output / "tts/seg_0002.wav").exists()
    assert not (project_output / "segments/source/seg_0002.mp4").exists()
    assert not (project_output / "segments/rendered/seg_0002.mp4").exists()

    saved_document = CanonicalTranscriptDocument.load(transcription_path)
    assert saved_document.segments[0].source_text == "Keep me"
    assert saved_document.segments[1].source_text == "Fresh tail 1"
    assert saved_document.segments[2].source_text == "Fresh tail 2"
    assert saved_document.segments[1].tts_source_hash == "__dirty__"

    saved_raw = RawTranscriptDocument.from_dict(json.loads(raw_path.read_text(encoding="utf-8")))
    assert [segment.source_text for segment in saved_raw.segments] == ["Keep me raw", "Fresh tail 1", "Fresh tail 2"]


def test_continue_transcription_splits_long_tail_into_chunks(tmp_path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    project_output = tmp_path / "project"
    project_output.mkdir()
    transcription_path = project_output / "transcription.json"
    raw_path = project_output / "transcription.source.json"
    audio_path = project_output / "audio" / "source.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"audio")

    document = CanonicalTranscriptDocument(
        summary="Summary",
        source_video="../input.mp4",
        source_audio="audio/source.wav",
        duration_ms=3500,
        transcription_model="transcribe-model",
        translation_model="translate-model",
        tts_model="tts-model",
        segments=[
            CanonicalTranscriptSegment(
                id="seg_0001",
                speaker_id="speaker_1",
                speaker_label="Speaker 1 - Zephyr",
                voice_name="Zephyr",
                speaker_tag="narrator",
                start_ms=0,
                end_ms=500,
                start_tc=ms_to_tc(0),
                end_tc=ms_to_tc(500),
                source_text="Keep me",
                kk_text="Мені сақта",
                emotion_tags=["serious"],
                tts_text="[serious] Мені сақта",
                tts_audio_file="tts/seg_0001.wav",
                source_video_file="segments/source/seg_0001.mp4",
                rendered_video_file="segments/rendered/seg_0001.mp4",
            )
        ],
    )
    document.save(transcription_path)
    raw_path.write_text(
        json.dumps(
            RawTranscriptDocument(summary="Raw summary", model="transcribe-model", segments=[]).to_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    service = EditorProjectService(
        input_video=input_video,
        output_dir=project_output,
        settings=RunSettings(),
    )
    monkeypatch.setattr("videoaudar.editor.TRANSCRIPTION_CHUNK_MS", 1000)

    transcribe_calls: list[str] = []

    class FakeGeminiService:
        def transcribe_audio(self, audio_path, model):
            transcribe_calls.append(audio_path.name)
            return RawTranscriptDocument(
                summary="Chunk summary",
                model=model,
                segments=[
                    RawTranscriptSegment(
                        speaker="Narrator",
                        start_ms=0,
                        end_ms=500,
                        source_text=f"Chunk {len(transcribe_calls)}",
                        emotion="neutral",
                    )
                ],
            )

        def translate_segments(self, segments_payload, model, allowed_tags):
            return [
                TranslationRecord(
                    id=item["id"],
                    kk_text=f"Аударма {index}",
                    lead_tag="serious",
                    extra_tag=None,
                    speaker_hint="narrator",
                )
                for index, item in enumerate(segments_payload, start=1)
            ]

    fake_service = FakeGeminiService()
    fake_runner = SimpleNamespace(
        prepare_project=lambda input_video, output_dir: SimpleNamespace(
            video_props={"width": 1920, "height": 1080},
            document=document,
            audio_path=audio_path,
            raw_transcription_path=raw_path,
        ),
        _service=lambda: fake_service,
        _resolve_translation_segment_id=lambda record_id, raw_by_id: record_id,
    )
    monkeypatch.setattr(service, "_runner", lambda **overrides: fake_runner)
    monkeypatch.setattr(
        "videoaudar.editor.cut_audio_segment",
        lambda input_audio, start_ms, end_ms, output_audio: output_audio.write_bytes(f"{start_ms}-{end_ms}".encode()),
    )

    payload = service.continue_transcription()

    assert transcribe_calls == [
        "continue_0000000500.wav",
        "continue_0000001500.wav",
        "continue_0000002500.wav",
    ]
    assert [segment["sourceText"] for segment in payload["segments"]] == ["Keep me", "Chunk 1", "Chunk 2", "Chunk 3"]
