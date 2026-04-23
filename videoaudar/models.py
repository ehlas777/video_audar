from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RawTranscriptSegment:
    speaker: str
    start_ms: int
    end_ms: int
    source_text: str
    emotion: str
    speaker_gender: str = "unknown"
    segment_kind: str = "speech"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawTranscriptSegment":
        return cls(
            speaker=str(payload["speaker"]).strip() or "Speaker",
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            source_text=str(payload["source_text"]).strip(),
            emotion=str(payload["emotion"]).strip().lower(),
            speaker_gender=str(payload.get("speaker_gender", "unknown")).strip().lower() or "unknown",
            segment_kind=str(payload.get("segment_kind", "speech")).strip().lower() or "speech",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RawTranscriptDocument:
    summary: str
    segments: list[RawTranscriptSegment]
    model: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawTranscriptDocument":
        return cls(
            summary=str(payload.get("summary", "")).strip(),
            segments=[RawTranscriptSegment.from_dict(item) for item in payload.get("segments", [])],
            model=str(payload.get("model", "")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "model": self.model,
            "segments": [segment.to_dict() for segment in self.segments],
        }


@dataclass(slots=True)
class TranslationRecord:
    id: str
    kk_text: str
    lead_tag: str
    extra_tag: str | None = None
    speaker_hint: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TranslationRecord":
        extra = payload.get("extra_tag")
        return cls(
            id=str(payload["id"]).strip(),
            kk_text=str(payload["kk_text"]).strip(),
            lead_tag=str(payload["lead_tag"]).strip(),
            extra_tag=str(extra).strip() if extra not in (None, "") else None,
            speaker_hint=str(payload.get("speaker_hint", "")).strip(),
        )


@dataclass(slots=True)
class BackgroundAudioCue:
    id: str
    kind: str
    start_ms: int
    end_ms: int
    start_tc: str
    end_tc: str
    prompt_en: str
    gain_db: float
    audio_file: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BackgroundAudioCue":
        return cls(
            id=str(payload["id"]),
            kind=str(payload["kind"]),
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            start_tc=str(payload["start_tc"]),
            end_tc=str(payload["end_tc"]),
            prompt_en=str(payload["prompt_en"]),
            gain_db=float(payload["gain_db"]),
            audio_file=str(payload.get("audio_file", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BackgroundAudioCuePlan:
    kind: str
    start_ms: int
    end_ms: int
    prompt_en: str
    gain_db: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BackgroundAudioCuePlan":
        return cls(
            kind=str(payload["kind"]).strip(),
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            prompt_en=str(payload["prompt_en"]).strip(),
            gain_db=float(payload["gain_db"]),
        )


@dataclass(slots=True)
class CanonicalTranscriptSegment:
    id: str
    speaker_id: str
    speaker_label: str
    voice_name: str
    speaker_tag: str
    start_ms: int
    end_ms: int
    start_tc: str
    end_tc: str
    source_text: str
    kk_text: str
    speaker_gender: str = "unknown"
    emotion_tags: list[str] = field(default_factory=list)
    tts_text: str = ""
    tts_audio_file: str = ""
    tts_source_hash: str = ""
    source_video_file: str = ""
    segment_kind: str = "source_video"
    image_prompt: str = ""
    image_file: str = ""
    image_source_hash: str = ""
    rendered_video_file: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CanonicalTranscriptSegment":
        return cls(
            id=str(payload["id"]),
            speaker_id=str(payload["speaker_id"]),
            speaker_label=str(payload["speaker_label"]),
            voice_name=str(payload["voice_name"]),
            speaker_tag=str(payload.get("speaker_tag", "")),
            speaker_gender=str(payload.get("speaker_gender", "unknown")).strip().lower() or "unknown",
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            start_tc=str(payload["start_tc"]),
            end_tc=str(payload["end_tc"]),
            source_text=str(payload["source_text"]),
            kk_text=str(payload.get("kk_text", "")),
            emotion_tags=[str(item) for item in payload.get("emotion_tags", [])],
            tts_text=str(payload.get("tts_text", "")),
            tts_audio_file=str(payload.get("tts_audio_file", "")),
            tts_source_hash=str(payload.get("tts_source_hash", "")),
            source_video_file=str(payload.get("source_video_file", "")),
            segment_kind=str(payload.get("segment_kind", "source_video") or "source_video"),
            image_prompt=str(payload.get("image_prompt", "")),
            image_file=str(payload.get("image_file", "")),
            image_source_hash=str(payload.get("image_source_hash", "")),
            rendered_video_file=str(payload.get("rendered_video_file", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CanonicalTranscriptDocument:
    summary: str
    source_video: str
    source_audio: str
    duration_ms: int
    transcription_model: str
    translation_model: str
    tts_model: str
    segments: list[CanonicalTranscriptSegment]
    project_type: str = "video"
    background_model: str = ""
    background_cues: list[BackgroundAudioCue] = field(default_factory=list)
    schema_version: int = 1

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CanonicalTranscriptDocument":
        return cls(
            summary=str(payload["summary"]),
            source_video=str(payload["source_video"]),
            source_audio=str(payload["source_audio"]),
            duration_ms=int(payload["duration_ms"]),
            project_type=str(payload.get("project_type", "video")).strip() or "video",
            transcription_model=str(payload["transcription_model"]),
            translation_model=str(payload["translation_model"]),
            tts_model=str(payload["tts_model"]),
            segments=[CanonicalTranscriptSegment.from_dict(item) for item in payload.get("segments", [])],
            background_model=str(payload.get("background_model", "")),
            background_cues=[BackgroundAudioCue.from_dict(item) for item in payload.get("background_cues", [])],
            schema_version=int(payload.get("schema_version", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "summary": self.summary,
            "source_video": self.source_video,
            "source_audio": self.source_audio,
            "duration_ms": self.duration_ms,
            "project_type": self.project_type,
            "transcription_model": self.transcription_model,
            "translation_model": self.translation_model,
            "tts_model": self.tts_model,
            "background_model": self.background_model,
            "segments": [segment.to_dict() for segment in self.segments],
            "background_cues": [cue.to_dict() for cue in self.background_cues],
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CanonicalTranscriptDocument":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def validate_canonical_payload(payload: dict[str, Any]) -> None:
    required_top_level = {
        "summary": str,
        "source_video": str,
        "source_audio": str,
        "duration_ms": int,
        "transcription_model": str,
        "translation_model": str,
        "tts_model": str,
        "background_model": str,
        "segments": list,
        "background_cues": list,
    }
    for key, expected_type in required_top_level.items():
        if key not in payload:
            raise ValueError(f"Missing top-level field: {key}")
        if not isinstance(payload[key], expected_type):
            raise ValueError(f"Invalid type for top-level field {key}: expected {expected_type.__name__}")

    required_segment_fields = {
        "id": str,
        "speaker_id": str,
        "speaker_label": str,
        "voice_name": str,
        "speaker_tag": str,
        "start_ms": int,
        "end_ms": int,
        "start_tc": str,
        "end_tc": str,
        "source_text": str,
        "kk_text": str,
        "emotion_tags": list,
        "tts_text": str,
        "tts_audio_file": str,
        "tts_source_hash": str,
        "source_video_file": str,
        "segment_kind": str,
        "image_prompt": str,
        "image_file": str,
        "image_source_hash": str,
        "rendered_video_file": str,
    }
    required_background_fields = {
        "id": str,
        "kind": str,
        "start_ms": int,
        "end_ms": int,
        "start_tc": str,
        "end_tc": str,
        "prompt_en": str,
        "gain_db": (int, float),
        "audio_file": str,
    }
    for index, segment in enumerate(payload["segments"]):
        if not isinstance(segment, dict):
            raise ValueError(f"Segment {index} is not an object")
        for key, expected_type in required_segment_fields.items():
            if key not in segment:
                raise ValueError(f"Missing segment field {key} in segment {index}")
            if not isinstance(segment[key], expected_type):
                raise ValueError(
                    f"Invalid type for segment field {key} in segment {index}: expected {expected_type.__name__}"
                )
    for index, cue in enumerate(payload["background_cues"]):
        if not isinstance(cue, dict):
            raise ValueError(f"Background cue {index} is not an object")
        for key, expected_type in required_background_fields.items():
            if key not in cue:
                raise ValueError(f"Missing background cue field {key} in cue {index}")
            if not isinstance(cue[key], expected_type):
                expected_name = (
                    "/".join(item.__name__ for item in expected_type)
                    if isinstance(expected_type, tuple)
                    else expected_type.__name__
                )
                raise ValueError(
                    f"Invalid type for background cue field {key} in cue {index}: expected {expected_name}"
                )
