from __future__ import annotations

import re
from os import path as os_path
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from .models import CanonicalTranscriptDocument, CanonicalTranscriptSegment, RawTranscriptDocument, RawTranscriptSegment
from .timecode import clamp_ms, ms_to_tc

DEFAULT_VOICE_CYCLE = ("Zephyr", "Puck", "Kore", "Aoede", "Charon", "Leda")
MALE_VOICE_HINTS = {"Puck", "Kore", "Charon"}
FEMALE_VOICE_HINTS = {"Zephyr", "Aoede", "Leda"}
MIN_ORIGINAL_AUDIO_GAP_MS = 3000
ALLOWED_TAGS = (
    "amused",
    "serious",
    "curious",
    "excited",
    "sad",
    "angry",
    "laughs",
    "sighs",
    "whispers",
    "shouting",
    "tired",
    "panicked",
    "gasp",
    "giggles",
)
ALLOWED_TAG_SET = set(ALLOWED_TAGS)
MOOD_TAGS = {"amused", "serious", "curious", "excited", "sad", "angry", "tired", "panicked"}
NONVERBAL_TAGS = {"laughs", "sighs", "whispers", "shouting", "gasp", "giggles"}
COARSE_TO_LEAD_TAG = {
    "happy": "amused",
    "sad": "sad",
    "angry": "angry",
    "neutral": "serious",
}


def normalize_speaker_key(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip())
    return cleaned.casefold() or "speaker"


def normalize_speaker_hint(value: str | None) -> str:
    if value is None:
        return "narrator"
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "narrator"


def split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?。！？])\s+", normalized)
    return [part.strip() for part in parts if part.strip()]


def split_multisentence_segment(segment: RawTranscriptSegment) -> list[RawTranscriptSegment]:
    if segment.segment_kind != "speech":
        return [segment]
    sentences = split_sentences(segment.source_text)
    if len(sentences) <= 1:
        return [segment]

    total_duration = max(1, segment.end_ms - segment.start_ms)
    weights = [max(1, len(sentence)) for sentence in sentences]
    total_weight = sum(weights)
    boundaries = [segment.start_ms]
    cumulative = 0
    for index, weight in enumerate(weights[:-1], start=1):
        cumulative += weight
        boundary = segment.start_ms + round(total_duration * cumulative / total_weight)
        boundary = max(boundaries[-1] + 1, boundary)
        boundaries.append(boundary)
    boundaries.append(segment.end_ms)

    output: list[RawTranscriptSegment] = []
    for index, sentence in enumerate(sentences):
        output.append(
            RawTranscriptSegment(
                speaker=segment.speaker,
                start_ms=boundaries[index],
                end_ms=max(boundaries[index] + 1, boundaries[index + 1]),
                source_text=sentence,
                emotion=segment.emotion,
                speaker_gender=segment.speaker_gender,
                segment_kind=segment.segment_kind,
            )
        )
    output[-1].end_ms = segment.end_ms
    return output


def explode_multisentence_segments(segments: Sequence[RawTranscriptSegment]) -> list[RawTranscriptSegment]:
    output: list[RawTranscriptSegment] = []
    for segment in segments:
        output.extend(split_multisentence_segment(segment))
    return output


def sanitize_segments(segments: Sequence[RawTranscriptSegment], duration_ms: int) -> list[RawTranscriptSegment]:
    if not segments:
        return []

    sanitized: list[RawTranscriptSegment] = []
    prev_end = 0
    for segment in segments:
        start = clamp_ms(int(segment.start_ms), 0, max(0, duration_ms - 1))
        end = clamp_ms(int(segment.end_ms), 1, duration_ms)
        start = max(start, prev_end)
        if end <= start:
            end = min(duration_ms, start + 1)
        if start >= duration_ms or end <= start:
            continue
        sanitized.append(
            RawTranscriptSegment(
                speaker=segment.speaker,
                start_ms=start,
                end_ms=end,
                source_text=segment.source_text.strip(),
                emotion=segment.emotion,
                speaker_gender=normalize_speaker_gender(segment.speaker_gender),
                segment_kind=normalize_segment_kind(segment.segment_kind),
            )
        )
        prev_end = end
    return sanitized


def normalize_speaker_gender(value: str | None) -> str:
    cleaned = str(value or "").strip().lower()
    if cleaned in {"male", "female"}:
        return cleaned
    return "unknown"


def normalize_segment_kind(value: str | None) -> str:
    cleaned = str(value or "").strip().lower()
    if cleaned == "original_audio":
        return "original_audio"
    return "speech"


def infer_speaker_gender(*, speaker: str, speaker_gender: str | None = None) -> str:
    normalized = normalize_speaker_gender(speaker_gender)
    if normalized != "unknown":
        return normalized
    lowered = normalize_speaker_key(speaker)
    if lowered.startswith("male") or lowered.startswith("man") or lowered.startswith("boy"):
        return "male"
    if lowered.startswith("female") or lowered.startswith("woman") or lowered.startswith("girl"):
        return "female"
    return "unknown"


def select_voice_name(
    *,
    gender_hint: str,
    voice_cycle: Sequence[str],
    slot_index: int,
) -> str:
    voice_cycle = tuple(voice_cycle) or DEFAULT_VOICE_CYCLE
    normalized_gender = normalize_speaker_gender(gender_hint)
    if normalized_gender == "male":
        matching = [voice for voice in voice_cycle if voice in MALE_VOICE_HINTS]
        if matching:
            return matching[(slot_index - 1) % len(matching)]
    if normalized_gender == "female":
        matching = [voice for voice in voice_cycle if voice in FEMALE_VOICE_HINTS]
        if matching:
            return matching[(slot_index - 1) % len(matching)]
    return voice_cycle[(slot_index - 1) % len(voice_cycle)]


def inject_long_non_speech_segments(
    segments: Sequence[RawTranscriptSegment],
    *,
    range_start_ms: int,
    range_end_ms: int,
    min_gap_ms: int = MIN_ORIGINAL_AUDIO_GAP_MS,
) -> list[RawTranscriptSegment]:
    output: list[RawTranscriptSegment] = []
    cursor = max(0, int(range_start_ms))
    end_limit = max(cursor, int(range_end_ms))
    min_gap_ms = max(1, int(min_gap_ms))
    for segment in segments:
        if segment.start_ms - cursor >= min_gap_ms:
            output.append(
                RawTranscriptSegment(
                    speaker="original_audio",
                    start_ms=cursor,
                    end_ms=segment.start_ms,
                    source_text="",
                    emotion="neutral",
                    speaker_gender="unknown",
                    segment_kind="original_audio",
                )
            )
        output.append(segment)
        cursor = max(cursor, segment.end_ms)
    if end_limit - cursor >= min_gap_ms:
        output.append(
            RawTranscriptSegment(
                speaker="original_audio",
                start_ms=cursor,
                end_ms=end_limit,
                source_text="",
                emotion="neutral",
                speaker_gender="unknown",
                segment_kind="original_audio",
            )
        )
    if output:
        return output
    if end_limit - cursor >= min_gap_ms:
        return [
            RawTranscriptSegment(
                speaker="original_audio",
                start_ms=cursor,
                end_ms=end_limit,
                source_text="",
                emotion="neutral",
                speaker_gender="unknown",
                segment_kind="original_audio",
            )
        ]
    return []


def sanitize_tag(tag: str | None) -> str | None:
    if tag is None:
        return None
    cleaned = tag.strip().strip("[]").strip().lower()
    if not cleaned:
        return None
    return cleaned if cleaned in ALLOWED_TAG_SET else None


def build_emotion_tags(coarse_emotion: str, lead_tag: str | None, extra_tag: str | None) -> list[str]:
    requested_lead = sanitize_tag(lead_tag)
    requested_extra = sanitize_tag(extra_tag)
    lead = requested_lead if requested_lead in MOOD_TAGS else COARSE_TO_LEAD_TAG.get(coarse_emotion, "serious")
    extra = requested_extra if requested_extra in NONVERBAL_TAGS else None
    if extra == lead:
        extra = None
    tags = [lead]
    if extra:
        tags.append(extra)
    return tags


def build_tts_text(kk_text: str, emotion_tags: Sequence[str]) -> str:
    cleaned_text = re.sub(r"\s+", " ", kk_text.strip())
    if not cleaned_text:
        return ""
    if not emotion_tags:
        return cleaned_text
    prefix = f"[{emotion_tags[0]}]"
    if len(emotion_tags) == 1:
        return f"{prefix} {cleaned_text}"
    suffix = " ".join(f"[{tag}]" for tag in emotion_tags[1:])
    return f"{prefix} {cleaned_text} {suffix}"


def relative_path(path: Path, root: Path) -> str:
    return os_path.relpath(path.resolve(), root.resolve())


def build_canonical_document(
    raw_document: RawTranscriptDocument,
    duration_ms: int,
    source_video: Path,
    source_audio: Path,
    output_dir: Path,
    transcription_model: str,
    translation_model: str,
    tts_model: str,
    voice_cycle: Sequence[str],
    project_type: str = "video",
) -> CanonicalTranscriptDocument:
    voice_cycle = tuple(voice_cycle) or DEFAULT_VOICE_CYCLE
    speaker_slots: dict[str, tuple[str, str, str, str]] = {}
    gender_slot_counts = {"male": 0, "female": 0, "unknown": 0}
    segments: list[CanonicalTranscriptSegment] = []
    for index, segment in enumerate(raw_document.segments, start=1):
        if segment.segment_kind == "original_audio":
            segment_id = f"seg_{index:04d}"
            segments.append(
                CanonicalTranscriptSegment(
                    id=segment_id,
                    speaker_id="original_audio",
                    speaker_label="Original Audio",
                    voice_name="",
                    speaker_tag="original_audio",
                    speaker_gender="unknown",
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    start_tc=ms_to_tc(segment.start_ms),
                    end_tc=ms_to_tc(segment.end_ms),
                    source_text="",
                    kk_text="",
                    emotion_tags=[],
                    tts_text="",
                    tts_audio_file="",
                    source_video_file="",
                    segment_kind="original_audio",
                    image_prompt="",
                    image_file="",
                    image_source_hash="",
                    rendered_video_file=relative_path(output_dir / "segments" / "rendered" / f"{segment_id}.mp4", output_dir),
                )
            )
            continue
        speaker_key = normalize_speaker_key(segment.speaker)
        speaker_gender = infer_speaker_gender(speaker=segment.speaker, speaker_gender=segment.speaker_gender)
        if speaker_key not in speaker_slots:
            speaker_index = len(speaker_slots) + 1
            gender_slot_counts[speaker_gender] += 1
            voice_name = select_voice_name(
                gender_hint=speaker_gender,
                voice_cycle=voice_cycle,
                slot_index=gender_slot_counts[speaker_gender],
            )
            speaker_id = f"speaker_{speaker_index}"
            speaker_label = f"Speaker {speaker_index} - {voice_name}"
            speaker_slots[speaker_key] = (speaker_id, speaker_label, voice_name, speaker_gender)
        speaker_id, speaker_label, voice_name, speaker_gender = speaker_slots[speaker_key]
        segment_id = f"seg_{index:04d}"
        segments.append(
            CanonicalTranscriptSegment(
                id=segment_id,
                speaker_id=speaker_id,
                speaker_label=speaker_label,
                voice_name=voice_name,
                speaker_tag=speaker_key,
                speaker_gender=speaker_gender,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                start_tc=ms_to_tc(segment.start_ms),
                end_tc=ms_to_tc(segment.end_ms),
                source_text=segment.source_text,
                kk_text="",
                emotion_tags=[],
                tts_text="",
                tts_audio_file=relative_path(output_dir / "tts" / f"{segment_id}.wav", output_dir),
                source_video_file=relative_path(output_dir / "segments" / "source" / f"{segment_id}.mp4", output_dir),
                rendered_video_file=relative_path(output_dir / "segments" / "rendered" / f"{segment_id}.mp4", output_dir),
            )
        )

    return CanonicalTranscriptDocument(
        summary=raw_document.summary,
        source_video=relative_path(source_video, output_dir),
        source_audio=relative_path(source_audio, output_dir),
        duration_ms=duration_ms,
        project_type=project_type,
        transcription_model=transcription_model,
        translation_model=translation_model,
        tts_model=tts_model,
        segments=segments,
    )


def apply_translations(
    document: CanonicalTranscriptDocument,
    translations: dict[str, tuple[str, list[str], str]],
    voice_cycle: Sequence[str] | None = None,
) -> CanonicalTranscriptDocument:
    voice_cycle = tuple(voice_cycle or DEFAULT_VOICE_CYCLE)
    semantic_slots: dict[str, tuple[str, str, str, str]] = {}
    gender_slot_counts = {"male": 0, "female": 0, "unknown": 0}
    translated_segments: list[CanonicalTranscriptSegment] = []
    for segment in document.segments:
        if segment.segment_kind == "original_audio":
            translated_segments.append(segment)
            continue
        if segment.id not in translations:
            raise ValueError(f"Missing translation for segment {segment.id}")
        kk_text, emotion_tags, speaker_hint = translations[segment.id]
        semantic_key = normalize_speaker_hint(speaker_hint or segment.speaker_tag or segment.speaker_id)
        if semantic_key not in semantic_slots:
            speaker_index = len(semantic_slots) + 1
            speaker_gender = normalize_speaker_gender(segment.speaker_gender)
            gender_slot_counts[speaker_gender] += 1
            voice_name = select_voice_name(
                gender_hint=speaker_gender,
                voice_cycle=voice_cycle,
                slot_index=gender_slot_counts[speaker_gender],
            )
            speaker_id = f"speaker_{speaker_index}"
            speaker_label = f"Speaker {speaker_index} - {voice_name}"
            semantic_slots[semantic_key] = (speaker_id, speaker_label, voice_name, speaker_gender)
        speaker_id, speaker_label, voice_name, speaker_gender = semantic_slots[semantic_key]
        translated_segments.append(
            replace(
                segment,
                speaker_id=speaker_id,
                speaker_label=speaker_label,
                voice_name=voice_name,
                speaker_tag=semantic_key,
                speaker_gender=speaker_gender,
                kk_text=kk_text,
                emotion_tags=list(emotion_tags),
                tts_text=build_tts_text(kk_text, emotion_tags),
            )
        )

    return CanonicalTranscriptDocument(
        summary=document.summary,
        source_video=document.source_video,
        source_audio=document.source_audio,
        duration_ms=document.duration_ms,
        project_type=document.project_type,
        transcription_model=document.transcription_model,
        translation_model=document.translation_model,
        tts_model=document.tts_model,
        segments=translated_segments,
        background_model=document.background_model,
        background_cues=list(document.background_cues),
        schema_version=document.schema_version,
    )


def build_translation_prompt_segments(document: CanonicalTranscriptDocument) -> list[dict[str, str | int]]:
    payload: list[dict[str, str | int]] = []
    speech_segments = [segment for segment in document.segments if segment.segment_kind != "original_audio"]
    for index, segment in enumerate(speech_segments):
        previous_text = speech_segments[index - 1].source_text if index > 0 else ""
        next_text = speech_segments[index + 1].source_text if index + 1 < len(speech_segments) else ""
        payload.append(
            {
                "id": segment.id,
                "raw_speaker_label": segment.speaker_tag or segment.speaker_label,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "target_ms": segment.end_ms - segment.start_ms,
                "previous_source_text": previous_text,
                "source_text": segment.source_text,
                "next_source_text": next_text,
            }
        )
    return payload


def build_append_translation_prompt_segments(
    document: CanonicalTranscriptDocument,
    raw_segments: Sequence[RawTranscriptSegment],
    *,
    start_index: int,
) -> list[dict[str, str | int]]:
    payload: list[dict[str, str | int]] = []
    speech_segments = [segment for segment in document.segments if segment.segment_kind != "original_audio"]
    previous_text = speech_segments[-1].source_text if speech_segments else ""
    speech_raw_segments = [segment for segment in raw_segments if segment.segment_kind != "original_audio"]
    for index, segment in enumerate(raw_segments, start=start_index):
        if segment.segment_kind == "original_audio":
            continue
        speech_index = len(payload)
        next_text = speech_raw_segments[speech_index + 1].source_text if speech_index + 1 < len(speech_raw_segments) else ""
        payload.append(
            {
                "id": f"seg_{index:04d}",
                "raw_speaker_label": segment.speaker,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "target_ms": segment.end_ms - segment.start_ms,
                "previous_source_text": previous_text,
                "source_text": segment.source_text,
                "next_source_text": next_text,
            }
        )
        previous_text = segment.source_text
    return payload


def append_translated_segments(
    document: CanonicalTranscriptDocument,
    raw_segments: Sequence[RawTranscriptSegment],
    translations: dict[str, tuple[str, list[str], str]],
    *,
    start_index: int,
    output_dir: Path,
    voice_cycle: Sequence[str] | None = None,
) -> CanonicalTranscriptDocument:
    voice_cycle = tuple(voice_cycle or DEFAULT_VOICE_CYCLE) or DEFAULT_VOICE_CYCLE
    semantic_slots: dict[str, tuple[str, str, str, str]] = {}
    max_speaker_index = 0
    gender_slot_counts = {"male": 0, "female": 0, "unknown": 0}
    for segment in document.segments:
        semantic_key = normalize_speaker_hint(segment.speaker_tag or segment.speaker_id)
        if semantic_key not in semantic_slots:
            speaker_gender = normalize_speaker_gender(segment.speaker_gender)
            semantic_slots[semantic_key] = (segment.speaker_id, segment.speaker_label, segment.voice_name, speaker_gender)
            gender_slot_counts[speaker_gender] += 1
        match = re.search(r"(\d+)$", segment.speaker_id)
        if match:
            max_speaker_index = max(max_speaker_index, int(match.group(1)))

    appended_segments: list[CanonicalTranscriptSegment] = []
    next_speaker_index = max(len(semantic_slots), max_speaker_index) + 1
    for offset, raw_segment in enumerate(raw_segments):
        segment_id = f"seg_{start_index + offset:04d}"
        if raw_segment.segment_kind == "original_audio":
            appended_segments.append(
                CanonicalTranscriptSegment(
                    id=segment_id,
                    speaker_id="original_audio",
                    speaker_label="Original Audio",
                    voice_name="",
                    speaker_tag="original_audio",
                    speaker_gender="unknown",
                    start_ms=raw_segment.start_ms,
                    end_ms=raw_segment.end_ms,
                    start_tc=ms_to_tc(raw_segment.start_ms),
                    end_tc=ms_to_tc(raw_segment.end_ms),
                    source_text="",
                    kk_text="",
                    emotion_tags=[],
                    tts_text="",
                    tts_audio_file="",
                    source_video_file="",
                    segment_kind="original_audio",
                    image_prompt="",
                    image_file="",
                    image_source_hash="",
                    rendered_video_file=relative_path(output_dir / "segments" / "rendered" / f"{segment_id}.mp4", output_dir),
                )
            )
            continue
        if segment_id not in translations:
            raise ValueError(f"Missing translation for segment {segment_id}")
        kk_text, emotion_tags, speaker_hint = translations[segment_id]
        semantic_key = normalize_speaker_hint(speaker_hint or raw_segment.speaker)
        speaker_gender = infer_speaker_gender(speaker=raw_segment.speaker, speaker_gender=raw_segment.speaker_gender)
        if semantic_key not in semantic_slots:
            speaker_index = next_speaker_index
            next_speaker_index += 1
            gender_slot_counts[speaker_gender] += 1
            voice_name = select_voice_name(
                gender_hint=speaker_gender,
                voice_cycle=voice_cycle,
                slot_index=gender_slot_counts[speaker_gender],
            )
            speaker_id = f"speaker_{speaker_index}"
            speaker_label = f"Speaker {speaker_index} - {voice_name}"
            semantic_slots[semantic_key] = (speaker_id, speaker_label, voice_name, speaker_gender)
        speaker_id, speaker_label, voice_name, speaker_gender = semantic_slots[semantic_key]
        appended_segments.append(
            CanonicalTranscriptSegment(
                id=segment_id,
                speaker_id=speaker_id,
                speaker_label=speaker_label,
                voice_name=voice_name,
                speaker_tag=semantic_key,
                speaker_gender=speaker_gender,
                start_ms=raw_segment.start_ms,
                end_ms=raw_segment.end_ms,
                start_tc=ms_to_tc(raw_segment.start_ms),
                end_tc=ms_to_tc(raw_segment.end_ms),
                source_text=raw_segment.source_text,
                kk_text=kk_text,
                emotion_tags=list(emotion_tags),
                tts_text=build_tts_text(kk_text, emotion_tags),
                tts_audio_file=relative_path(output_dir / "tts" / f"{segment_id}.wav", output_dir),
                source_video_file=relative_path(output_dir / "segments" / "source" / f"{segment_id}.mp4", output_dir),
                rendered_video_file=relative_path(output_dir / "segments" / "rendered" / f"{segment_id}.mp4", output_dir),
            )
        )

    summary = document.summary.strip()
    return CanonicalTranscriptDocument(
        summary=summary,
        source_video=document.source_video,
        source_audio=document.source_audio,
        duration_ms=document.duration_ms,
        project_type=document.project_type,
        transcription_model=document.transcription_model,
        translation_model=document.translation_model,
        tts_model=document.tts_model,
        segments=[*document.segments, *appended_segments],
        background_model=document.background_model,
        background_cues=list(document.background_cues),
        schema_version=document.schema_version,
    )


def build_background_prompt_segments(document: CanonicalTranscriptDocument) -> list[dict[str, str | int | list[str]]]:
    payload: list[dict[str, str | int | list[str]]] = []
    for segment in document.segments:
        if segment.segment_kind == "original_audio":
            continue
        payload.append(
            {
                "id": segment.id,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "speaker_tag": segment.speaker_tag,
                "source_text": segment.source_text,
                "kk_text": segment.kk_text,
                "emotion_tags": list(segment.emotion_tags),
            }
        )
    return payload
