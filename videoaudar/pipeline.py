from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import signal
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from .gemini import GeminiService
from .media import (
    DEFAULT_OUTPUT_FPS,
    concat_segments,
    cut_video_segment_with_audio,
    cut_video_segment,
    ensure_media_tools,
    extract_audio,
    fps_to_frame_ms,
    get_media_duration_ms,
    get_video_stream_count,
    get_video_properties,
    mix_background_audio,
    render_image_segment,
    retime_and_mux_segment,
)
from .models import BackgroundAudioCue, CanonicalTranscriptDocument, CanonicalTranscriptSegment, RawTranscriptDocument, validate_canonical_payload
from .transcript import (
    ALLOWED_TAGS,
    DEFAULT_VOICE_CYCLE,
    apply_translations,
    build_background_prompt_segments,
    build_canonical_document,
    build_emotion_tags,
    build_translation_prompt_segments,
    inject_long_non_speech_segments,
    sanitize_segments,
)
from .timecode import ms_to_tc

SOURCE_CONTEXT_VERSION = 6
DIRTY_ASSET_HASH = "__dirty__"


@dataclass(slots=True)
class RunSettings:
    project_type: str = "video"
    transcription_model: str = "gemini-3-flash-preview"
    translation_model: str = "gemini-3-flash-preview"
    tts_model: str = "gemini-3.1-flash-tts-preview"
    image_model: str = "imagen-3.0-generate-002"
    tts_backend: str = ""
    tts_pcm_sample_rate: int = 0
    voice_cycle: tuple[str, ...] = DEFAULT_VOICE_CYCLE
    tts_min_interval_seconds: float = 7.0
    enable_background_audio: bool = False
    background_model: str = "lyria-3-clip-preview"
    background_max_cues: int = 8
    segment_ids: tuple[str, ...] = ()
    voice_name: str = ""
    force: bool = False

    def __post_init__(self) -> None:
        self.tts_min_interval_seconds = max(7.0, float(self.tts_min_interval_seconds))
        self.tts_pcm_sample_rate = max(0, int(self.tts_pcm_sample_rate))
        if not self.tts_backend:
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                self.tts_backend = "gemini"
            elif os.environ.get("VERTEX_API_KEY"):
                self.tts_backend = "vertex"
            else:
                self.tts_backend = "gemini"


def _call_transcribe_audio(service: Any, *, audio_path: Path, model: str, project_type: str) -> RawTranscriptDocument:
    method = service.transcribe_audio
    kwargs: dict[str, Any] = {
        "audio_path": audio_path,
        "model": model,
    }
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        signature = None
    if signature is None:
        kwargs["project_type"] = project_type
    else:
        parameters = signature.parameters.values()
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters) or "project_type" in signature.parameters:
            kwargs["project_type"] = project_type
    return method(**kwargs)


@dataclass(slots=True)
class PreparedProject:
    input_video: Path
    output_dir: Path
    audio_path: Path
    raw_transcription_path: Path
    transcription_path: Path
    final_video_path: Path
    final_dry_video_path: Path
    source_context_path: Path
    duration_ms: int
    video_props: dict[str, Any]
    document: CanonicalTranscriptDocument


class PipelineRunner:
    def __init__(self, settings: RunSettings | None = None, gemini_service: GeminiService | None = None) -> None:
        self.settings = settings or RunSettings()
        self.gemini_service = gemini_service

    def prepare_project(self, input_video: Path, output_dir: Path) -> PreparedProject:
        input_video = input_video.resolve()
        output_dir = output_dir.resolve()
        ensure_media_tools()
        self._cleanup_stale_tts_workers(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "audio").mkdir(exist_ok=True)
        (output_dir / "tts").mkdir(exist_ok=True)
        (output_dir / "background").mkdir(exist_ok=True)
        (output_dir / "images").mkdir(exist_ok=True)
        (output_dir / "segments" / "source").mkdir(parents=True, exist_ok=True)
        (output_dir / "segments" / "rendered").mkdir(parents=True, exist_ok=True)

        audio_path = output_dir / "audio" / "source.wav"
        raw_transcription_path = output_dir / "transcription.source.json"
        transcription_path = output_dir / "transcription.json"
        final_video_path = output_dir / "final.mp4"
        final_dry_video_path = output_dir / "final.dry.mp4"
        source_context_path = output_dir / "source_context.json"

        duration_ms = get_media_duration_ms(input_video)
        video_props = get_video_properties(input_video)
        current_source_context = self._build_source_context(input_video, duration_ms)

        cache_reset_reason = self._cache_reset_reason(
            output_dir=output_dir,
            source_context_path=source_context_path,
            current_source_context=current_source_context,
        )
        if cache_reset_reason:
            print(f"[resume] {cache_reset_reason}; clearing stale artifacts", flush=True)
            self._reset_output_cache(output_dir)

        if self.settings.force or not audio_path.exists():
            extract_audio(input_video, audio_path)

        source_context_path.write_text(json.dumps(current_source_context, ensure_ascii=False, indent=2), encoding="utf-8")

        if not self.settings.force and transcription_path.exists():
            document = CanonicalTranscriptDocument.load(transcription_path)
            validate_canonical_payload(document.to_dict())
            self._validate_requested_segments(document)
            print(self._resume_status_line(document, output_dir), flush=True)
        else:
            document = self._build_transcript(
                input_video=input_video,
                output_dir=output_dir,
                audio_path=audio_path,
                raw_transcription_path=raw_transcription_path,
                duration_ms=duration_ms,
            )
            document.save(transcription_path)
            self._validate_requested_segments(document)

        return PreparedProject(
            input_video=input_video,
            output_dir=output_dir,
            audio_path=audio_path,
            raw_transcription_path=raw_transcription_path,
            transcription_path=transcription_path,
            final_video_path=final_video_path,
            final_dry_video_path=final_dry_video_path,
            source_context_path=source_context_path,
            duration_ms=duration_ms,
            video_props=video_props,
            document=document,
        )

    def run(self, input_video: Path, output_dir: Path) -> tuple[CanonicalTranscriptDocument, Path | None]:
        prepared = self.prepare_project(input_video, output_dir)
        document = prepared.document
        output_fps = DEFAULT_OUTPUT_FPS

        document = self._plan_background_audio(
            document=document,
            output_dir=prepared.output_dir,
            transcription_path=prepared.transcription_path,
        )

        document = self._synthesize_tts(
            document=document,
            output_dir=prepared.output_dir,
            transcription_path=prepared.transcription_path,
        )
        document = self._render_segments(
            document=document,
            input_video=prepared.input_video,
            output_dir=prepared.output_dir,
            duration_ms=prepared.duration_ms,
            source_fps=prepared.video_props["fps"],
            render_fps=output_fps,
            output_width=int(prepared.video_props["width"]),
            output_height=int(prepared.video_props["height"]),
            transcription_path=prepared.transcription_path,
        )
        self._validate_rendered_segments(document, prepared.output_dir)
        final_output_path: Path | None = None
        if not self.settings.segment_ids or self._has_all_rendered_segments(document, prepared.output_dir):
            concat_segments(
                [prepared.output_dir / segment.rendered_video_file for segment in document.segments],
                prepared.final_dry_video_path if self.settings.enable_background_audio else prepared.final_video_path,
                fps=output_fps,
            )
            final_output_path = prepared.final_video_path
        else:
            print("[final] skipped concat; some non-selected rendered segments are missing", flush=True)
        if self.settings.enable_background_audio:
            document = self._synthesize_background_audio(
                document=document,
                output_dir=prepared.output_dir,
                transcription_path=prepared.transcription_path,
            )
            if final_output_path is not None:
                self._mix_background_audio(document, prepared.final_dry_video_path, prepared.final_video_path, prepared.output_dir)
        return document, final_output_path

    def _service(self) -> GeminiService:
        if self.gemini_service is None:
            self.gemini_service = GeminiService(
                tts_backend=self.settings.tts_backend,
                tts_min_interval_seconds=self.settings.tts_min_interval_seconds,
                tts_pcm_sample_rate=self.settings.tts_pcm_sample_rate or None,
            )
        return self.gemini_service

    def _build_transcript(
        self,
        *,
        input_video: Path,
        output_dir: Path,
        audio_path: Path,
        raw_transcription_path: Path,
        duration_ms: int,
    ) -> CanonicalTranscriptDocument:
        service = self._service()
        if not self.settings.force and raw_transcription_path.exists():
            raw_payload = json.loads(raw_transcription_path.read_text(encoding="utf-8"))
            raw_document = RawTranscriptDocument.from_dict(raw_payload)
        else:
            raw_document = _call_transcribe_audio(
                service,
                audio_path=audio_path,
                model=self.settings.transcription_model,
                project_type=self.settings.project_type,
            )
            raw_transcription_path.write_text(
                json.dumps(raw_document.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        prepared_segments = sanitize_segments(raw_document.segments, duration_ms=duration_ms)
        prepared_segments = inject_long_non_speech_segments(
            prepared_segments,
            range_start_ms=0,
            range_end_ms=duration_ms,
        )
        prepared_raw = RawTranscriptDocument(
            summary=raw_document.summary,
            segments=prepared_segments,
            model=raw_document.model or self.settings.transcription_model,
        )
        document = build_canonical_document(
            raw_document=prepared_raw,
            duration_ms=duration_ms,
            source_video=input_video,
            source_audio=audio_path,
            output_dir=output_dir,
            project_type=self.settings.project_type,
            transcription_model=self.settings.transcription_model,
            translation_model=self.settings.translation_model,
            tts_model=self.settings.tts_model,
            voice_cycle=self.settings.voice_cycle,
        )

        translation_records = service.translate_segments(
            segments_payload=build_translation_prompt_segments(document),
            model=self.settings.translation_model,
            allowed_tags=ALLOWED_TAGS,
        )
        translation_map = {}
        raw_by_id = {segment.id: raw_segment for segment, raw_segment in zip(document.segments, prepared_raw.segments, strict=True)}
        for record in translation_records:
            resolved_id = self._resolve_translation_segment_id(record.id, raw_by_id)
            raw_segment = raw_by_id[resolved_id]
            translation_map[resolved_id] = (
                record.kk_text,
                build_emotion_tags(raw_segment.emotion, record.lead_tag, record.extra_tag),
                record.speaker_hint,
            )
        document = apply_translations(document, translation_map, voice_cycle=self.settings.voice_cycle)
        validate_canonical_payload(document.to_dict())
        return document

    def _resolve_translation_segment_id(
        self,
        record_id: str,
        raw_by_id: dict[str, object],
    ) -> str:
        if record_id in raw_by_id:
            return record_id

        match = re.search(r"(\d+)$", record_id)
        if match:
            numeric_id = int(match.group(1))
            candidate = f"seg_{numeric_id:04d}"
            if candidate in raw_by_id:
                return candidate

        known_ids = ", ".join(list(raw_by_id)[:5])
        raise KeyError(
            f"Unknown translation segment id '{record_id}'. "
            f"Expected one of the canonical ids like: {known_ids}"
        )

    def _plan_background_audio(
        self,
        *,
        document: CanonicalTranscriptDocument,
        output_dir: Path,
        transcription_path: Path,
    ) -> CanonicalTranscriptDocument:
        if not self.settings.enable_background_audio:
            return document
        if document.background_cues and not self.settings.force:
            return document

        service = self._service()
        cue_records = service.plan_background_audio(
            summary=document.summary,
            segments_payload=build_background_prompt_segments(document),
            model=self.settings.translation_model,
            max_cues=self.settings.background_max_cues,
        )
        cue_records = sorted(cue_records, key=lambda item: (item.start_ms, item.end_ms, item.kind, item.prompt_en))
        background_cues: list[BackgroundAudioCue] = []
        for index, cue in enumerate(cue_records, start=1):
            start_ms = max(0, min(document.duration_ms - 1, cue.start_ms))
            end_ms = max(start_ms + 1, min(document.duration_ms, cue.end_ms))
            cue_id = f"bg_{index:04d}"
            background_cues.append(
                BackgroundAudioCue(
                    id=cue_id,
                    kind=cue.kind,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    start_tc=ms_to_tc(start_ms),
                    end_tc=ms_to_tc(end_ms),
                    prompt_en=cue.prompt_en,
                    gain_db=cue.gain_db,
                    audio_file=str((Path("background") / f"{cue_id}.wav").as_posix()),
                )
            )
        document = replace(
            document,
            background_model=self.settings.background_model,
            background_cues=background_cues,
        )
        document.save(transcription_path)
        return document

    def _synthesize_tts(
        self,
        *,
        document: CanonicalTranscriptDocument,
        output_dir: Path,
        transcription_path: Path,
    ) -> CanonicalTranscriptDocument:
        service = self._service()
        updated_segments = []
        changed = False
        for segment in document.segments:
            if segment.segment_kind == "original_audio":
                updated_segments.append(segment)
                continue
            if self.settings.segment_ids and segment.id not in self.settings.segment_ids:
                updated_segments.append(segment)
                continue
            tts_path = output_dir / segment.tts_audio_file
            updated_segment = self._apply_voice_override(segment)
            current_tts_hash = self._segment_tts_source_hash(updated_segment)
            needs_regen = (
                self.settings.force
                or not tts_path.exists()
                or bool(self.settings.segment_ids)
                or updated_segment.tts_source_hash == DIRTY_ASSET_HASH
                or (
                    bool(updated_segment.tts_source_hash)
                    and updated_segment.tts_source_hash != current_tts_hash
                )
            )
            if needs_regen:
                if self.settings.segment_ids:
                    selected_segments = [item for item in document.segments if item.id in self.settings.segment_ids]
                    selected_index = len(updated_segments) + 1
                    progress_label = f"{selected_index}/{len(selected_segments)}"
                else:
                    completed = sum(1 for existing in document.segments if (output_dir / existing.tts_audio_file).exists())
                    progress_label = f"{completed + 1}/{len(document.segments)}"
                print(
                    f"[tts {progress_label}] {updated_segment.id} "
                    f"{updated_segment.speaker_tag} -> {updated_segment.voice_name}",
                    flush=True,
                )
                actual_voice = service.synthesize_to_file(
                    updated_segment.tts_text,
                    updated_segment.voice_name,
                    self.settings.tts_model,
                    tts_path,
                    fallback_voice_names=self.settings.voice_cycle,
                ) or updated_segment.voice_name
                if actual_voice != updated_segment.voice_name:
                    updated_segment = replace(
                        updated_segment,
                        voice_name=actual_voice,
                        speaker_label=f"{updated_segment.speaker_id.replace('_', ' ').title()} - {actual_voice}",
                    )
                updated_segment = replace(
                    updated_segment,
                    tts_source_hash=self._segment_tts_source_hash(updated_segment),
                )
                changed = True
                updated_segments.append(updated_segment)
                document = replace(
                    document,
                    segments=[*updated_segments, *document.segments[len(updated_segments):]],
                )
                document.save(transcription_path)
                continue
            updated_segments.append(updated_segment)
        if changed:
            document = replace(document, segments=updated_segments)
            document.save(transcription_path)
        return document

    def _synthesize_background_audio(
        self,
        *,
        document: CanonicalTranscriptDocument,
        output_dir: Path,
        transcription_path: Path,
    ) -> CanonicalTranscriptDocument:
        if not self.settings.enable_background_audio or not document.background_cues:
            return document
        service = self._service()
        for index, cue in enumerate(document.background_cues, start=1):
            cue_path = output_dir / cue.audio_file
            if self.settings.force or not cue_path.exists():
                print(
                    f"[bg {index}/{len(document.background_cues)}] {cue.id} {cue.kind} "
                    f"{cue.start_tc}-{cue.end_tc}",
                    flush=True,
                )
                service.generate_background_audio_to_file(
                    prompt_en=cue.prompt_en,
                    kind=cue.kind,
                    model=document.background_model or self.settings.background_model,
                    output_path=cue_path,
                )
                document.save(transcription_path)
        return document

    def _render_segments(
        self,
        *,
        document: CanonicalTranscriptDocument,
        input_video: Path,
        output_dir: Path,
        duration_ms: int,
        source_fps: str,
        render_fps: str,
        output_width: int,
        output_height: int,
        transcription_path: Path,
    ) -> CanonicalTranscriptDocument:
        updated_segments = []
        changed = False
        frame_ms = fps_to_frame_ms(source_fps)
        for index, segment in enumerate(document.segments):
            selected_segment = bool(self.settings.segment_ids and segment.id in self.settings.segment_ids)
            if self.settings.segment_ids and not selected_segment:
                updated_segments.append(segment)
                continue
            rendered_video_path = output_dir / segment.rendered_video_file
            tts_audio_path = output_dir / segment.tts_audio_file if segment.tts_audio_file else None
            if segment.segment_kind == "generated_image":
                image_path = output_dir / segment.image_file
                if segment.image_source_hash == DIRTY_ASSET_HASH and image_path.exists():
                    raise RuntimeError(f"Segment {segment.id} image prompt changed; regenerate the image before rendering")
                if not image_path.exists():
                    raise RuntimeError(f"Segment {segment.id} is missing a generated image: {image_path}")
                if tts_audio_path is None:
                    raise RuntimeError(f"Segment {segment.id} is missing TTS audio configuration")
                if self.settings.force or selected_segment or self._needs_render(image_path, tts_audio_path, rendered_video_path):
                    print(f"[render {index + 1}/{len(document.segments)}] {segment.id} image", flush=True)
                    render_image_segment(
                        image_path,
                        tts_audio_path,
                        rendered_video_path,
                        width=output_width,
                        height=output_height,
                        fps=render_fps,
                    )
                    changed = True
                    document.save(transcription_path)
                updated_segments.append(segment)
                continue

            if segment.segment_kind == "original_audio":
                if self.settings.force or selected_segment or self._needs_original_audio_render(input_video, rendered_video_path):
                    print(f"[render {index + 1}/{len(document.segments)}] {segment.id} original", flush=True)
                    cut_video_segment_with_audio(input_video, segment.start_ms, segment.end_ms, rendered_video_path)
                    changed = True
                    document.save(transcription_path)
                updated_segments.append(segment)
                continue

            timeline_end_ms = self._next_source_timeline_start_ms(document.segments, index, duration_ms)
            source_start, source_end = self._resolve_source_span(
                segment_start=segment.start_ms,
                timeline_end_ms=timeline_end_ms,
                duration_ms=duration_ms,
                frame_ms=frame_ms,
            )
            source_video_path = output_dir / segment.source_video_file

            if self.settings.force or not self._is_valid_source_segment(source_video_path):
                print(f"[cut {index + 1}/{len(document.segments)}] {segment.id}", flush=True)
                cut_video_segment(input_video, source_start, source_end, source_video_path)
                changed = True
                document.save(transcription_path)
            if tts_audio_path is None:
                raise RuntimeError(f"Segment {segment.id} is missing TTS audio configuration")
            if self.settings.force or selected_segment or self._needs_render(source_video_path, tts_audio_path, rendered_video_path):
                print(f"[render {index + 1}/{len(document.segments)}] {segment.id}", flush=True)
                retime_and_mux_segment(source_video_path, tts_audio_path, rendered_video_path, fps=render_fps)
                changed = True
                document.save(transcription_path)
            updated_segments.append(segment)
        if changed:
            document = replace(document, segments=updated_segments)
            document.save(transcription_path)
        return document

    def _validate_requested_segments(self, document: CanonicalTranscriptDocument) -> None:
        if not self.settings.segment_ids:
            return
        known_ids = {segment.id for segment in document.segments}
        missing_ids = [segment_id for segment_id in self.settings.segment_ids if segment_id not in known_ids]
        if missing_ids:
            available = ", ".join(segment.id for segment in document.segments[:10])
            raise RuntimeError(
                f"Unknown segment id(s): {', '.join(missing_ids)}. "
                f"Available ids start with: {available}"
            )

    def _apply_voice_override(self, segment: CanonicalTranscriptSegment) -> CanonicalTranscriptSegment:
        if not self.settings.voice_name:
            return segment
        if self.settings.segment_ids and segment.id not in self.settings.segment_ids:
            return segment
        voice_name = self.settings.voice_name.strip()
        if not voice_name or voice_name == segment.voice_name:
            return segment
        return replace(
            segment,
            voice_name=voice_name,
            speaker_label=f"{segment.speaker_id.replace('_', ' ').title()} - {voice_name}",
        )

    def _mix_background_audio(
        self,
        document: CanonicalTranscriptDocument,
        dry_video_path: Path,
        final_video_path: Path,
        output_dir: Path,
    ) -> None:
        if not document.background_cues:
            shutil.copy2(dry_video_path, final_video_path)
            return
        if (
            not self.settings.force
            and final_video_path.exists()
            and final_video_path.stat().st_mtime_ns >= dry_video_path.stat().st_mtime_ns
            and all((output_dir / cue.audio_file).exists() and final_video_path.stat().st_mtime_ns >= (output_dir / cue.audio_file).stat().st_mtime_ns for cue in document.background_cues)
        ):
            return
        print(f"[mix] overlaying {len(document.background_cues)} background cue(s)", flush=True)
        mix_items = [
            {
                "audio_path": output_dir / cue.audio_file,
                "kind": cue.kind,
                "start_ms": cue.start_ms,
                "duration_ms": cue.end_ms - cue.start_ms,
                "gain_db": cue.gain_db,
            }
            for cue in document.background_cues
        ]
        mix_background_audio(dry_video_path, mix_items, final_video_path)

    def _next_source_timeline_start_ms(
        self,
        segments: Sequence[CanonicalTranscriptSegment],
        index: int,
        duration_ms: int,
    ) -> int:
        for next_segment in segments[index + 1 :]:
            if next_segment.segment_kind in {"source_video", "original_audio"}:
                return next_segment.start_ms
        return duration_ms

    def _resolve_source_span(
        self,
        *,
        segment_start: int,
        timeline_end_ms: int,
        duration_ms: int,
        frame_ms: int,
    ) -> tuple[int, int]:
        safe_frame_ms = max(1, frame_ms)
        latest_start = max(0, duration_ms - safe_frame_ms)
        source_start = min(max(0, segment_start), latest_start)
        source_end = min(duration_ms, max(source_start + safe_frame_ms, timeline_end_ms))
        if source_end <= source_start:
            source_start = latest_start
            source_end = duration_ms
        if source_end <= source_start:
            source_end = source_start + safe_frame_ms
        return source_start, source_end

    def _is_valid_source_segment(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            return get_video_stream_count(path) > 0 and get_media_duration_ms(path) > 0
        except RuntimeError:
            return False

    def _needs_original_audio_render(self, input_video: Path, rendered_video_path: Path) -> bool:
        if not rendered_video_path.exists():
            return True
        return input_video.stat().st_mtime_ns > rendered_video_path.stat().st_mtime_ns

    def _needs_render(self, source_video_path: Path, tts_audio_path: Path, rendered_video_path: Path) -> bool:
        if not rendered_video_path.exists():
            return True
        rendered_mtime = rendered_video_path.stat().st_mtime_ns
        return (
            source_video_path.stat().st_mtime_ns > rendered_mtime
            or tts_audio_path.stat().st_mtime_ns > rendered_mtime
        )

    def _segment_tts_source_hash(self, segment: CanonicalTranscriptSegment) -> str:
        payload = {
            "tts_text": segment.tts_text,
            "voice_name": segment.voice_name,
            "tts_model": self.settings.tts_model,
        }
        return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def _build_source_context(self, input_video: Path, duration_ms: int) -> dict[str, int | float | str]:
        stat = input_video.stat()
        return {
            "cache_version": SOURCE_CONTEXT_VERSION,
            "source_video": str(input_video.resolve()),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "duration_ms": int(duration_ms),
        }

    def _cache_reset_reason(
        self,
        *,
        output_dir: Path,
        source_context_path: Path,
        current_source_context: dict[str, int | float | str],
    ) -> str:
        if self.settings.force:
            return ""
        if source_context_path.exists():
            try:
                previous = json.loads(source_context_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return "source cache metadata is unreadable"
            if previous != current_source_context:
                return "source video changed"
            return ""
        if self._has_cached_outputs(output_dir):
            return "legacy output cache missing source fingerprint"
        return ""

    def _has_cached_outputs(self, output_dir: Path) -> bool:
        cached_paths = [
            output_dir / "audio" / "source.wav",
            output_dir / "transcription.source.json",
            output_dir / "transcription.json",
            output_dir / "final.dry.mp4",
            output_dir / "final.mp4",
        ]
        cached_dirs = [
            output_dir / "background",
            output_dir / "images",
            output_dir / "tts",
            output_dir / "segments" / "source",
            output_dir / "segments" / "rendered",
        ]
        if any(path.exists() for path in cached_paths):
            return True
        return any(path.exists() and any(path.iterdir()) for path in cached_dirs)

    def _reset_output_cache(self, output_dir: Path) -> None:
        cached_files = [
            output_dir / "transcription.source.json",
            output_dir / "transcription.json",
            output_dir / "final.dry.mp4",
            output_dir / "final.mp4",
            output_dir / "source_context.json",
            output_dir / "silence_boundaries.json",
            output_dir / "scene_boundaries.json",
        ]
        cached_dirs = [
            output_dir / "audio",
            output_dir / "background",
            output_dir / "images",
            output_dir / "tts",
            output_dir / "segments",
        ]
        for path in cached_files:
            path.unlink(missing_ok=True)
        for path in cached_dirs:
            if path.exists():
                shutil.rmtree(path)

    def _validate_rendered_segments(self, document: CanonicalTranscriptDocument, output_dir: Path) -> None:
        if self.settings.segment_ids:
            selected_segments = [segment for segment in document.segments if segment.id in self.settings.segment_ids]
            missing = [segment.id for segment in selected_segments if not (output_dir / segment.rendered_video_file).exists()]
            if missing:
                raise RuntimeError(f"Selected rendered segment(s) are missing: {', '.join(missing[:10])}")
            return
        missing = [segment.id for segment in document.segments if not (output_dir / segment.rendered_video_file).exists()]
        if missing:
            raise RuntimeError(f"Rendered segment(s) are missing: {', '.join(missing[:10])}")

    def _count_existing_tts(self, document: CanonicalTranscriptDocument, output_dir: Path) -> int:
        return sum(
            1
            for segment in document.segments
            if segment.tts_audio_file and (output_dir / segment.tts_audio_file).exists()
        )

    def _count_existing_source_segments(self, document: CanonicalTranscriptDocument, output_dir: Path) -> int:
        return sum(
            1
            for segment in document.segments
            if segment.segment_kind == "source_video" and segment.source_video_file and (output_dir / segment.source_video_file).exists()
        )

    def _count_existing_rendered_segments(self, document: CanonicalTranscriptDocument, output_dir: Path) -> int:
        return sum(1 for segment in document.segments if (output_dir / segment.rendered_video_file).exists())

    def _has_all_rendered_segments(self, document: CanonicalTranscriptDocument, output_dir: Path) -> bool:
        return all((output_dir / segment.rendered_video_file).exists() for segment in document.segments)

    def _resume_status_line(self, document: CanonicalTranscriptDocument, output_dir: Path) -> str:
        if self.settings.segment_ids:
            selected_segments = [segment for segment in document.segments if segment.id in self.settings.segment_ids]
            return (
                f"[resume] selected={len(selected_segments)} "
                f"tts={sum(1 for segment in selected_segments if segment.tts_audio_file and (output_dir / segment.tts_audio_file).exists())} "
                f"source={sum(1 for segment in selected_segments if segment.segment_kind == 'source_video' and segment.source_video_file and (output_dir / segment.source_video_file).exists())} "
                f"rendered={sum(1 for segment in selected_segments if (output_dir / segment.rendered_video_file).exists())}"
            )
        return (
            f"[resume] transcript={len(document.segments)} "
            f"tts={self._count_existing_tts(document, output_dir)} "
            f"source={self._count_existing_source_segments(document, output_dir)} "
            f"rendered={self._count_existing_rendered_segments(document, output_dir)}"
        )

    def _cleanup_stale_tts_workers(self, output_dir: Path) -> None:
        try:
            completed = subprocess.run(
                ["ps", "-ax", "-o", "pid=,command="],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return
        if completed.returncode != 0:
            return
        target = str((output_dir / "tts").resolve())
        current_pid = os.getpid()
        for line in completed.stdout.splitlines():
            if "videoaudar.tts_worker" not in line or target not in line:
                continue
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid == current_pid:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                continue
