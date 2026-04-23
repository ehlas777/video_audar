from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Sequence

from .media import run_command
from .models import BackgroundAudioCuePlan, RawTranscriptDocument, TranslationRecord
from .transcript import MOOD_TAGS, NONVERBAL_TAGS

MOOD_STYLE_HINTS = {
    "amused": "Use a lightly amused tone.",
    "serious": "Use a serious, clear tone.",
    "curious": "Use a curious, engaged tone.",
    "excited": "Use an energetic, lively tone.",
    "sad": "Use a gentle sad tone without dragging words.",
    "angry": "Use a firm angry tone without shouting unless explicitly requested.",
    "tired": "Use a tired tone, but keep the speech at normal speed.",
    "panicked": "Use an urgent panicked tone, but keep the speech crisp and understandable.",
}

DELIVERY_STYLE_HINTS = {
    "whispers": "Whisper the line softly, but keep the pacing normal.",
    "shouting": "Project the line strongly, but keep the pacing natural.",
}

INLINE_ACTION_TAGS = {"laughs", "sighs", "gasp", "giggles"}


class GeminiService:
    def __init__(
        self,
        api_key: str | None = None,
        vertex_api_key: str | None = None,
        tts_backend: str = "gemini",
        poll_interval_seconds: float = 2.0,
        file_activation_timeout_seconds: float = 180.0,
        tts_min_interval_seconds: float = 7.0,
        tts_pcm_sample_rate: int | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.vertex_api_key = vertex_api_key or os.environ.get("VERTEX_API_KEY")
        self.tts_backend = tts_backend
        self.poll_interval_seconds = poll_interval_seconds
        self.file_activation_timeout_seconds = max(0.01, float(file_activation_timeout_seconds))
        self.tts_min_interval_seconds = tts_min_interval_seconds
        self.tts_pcm_sample_rate = int(tts_pcm_sample_rate) if tts_pcm_sample_rate else None
        self._last_tts_request_started_at = 0.0
        self._client: Any | None = None
        self._tts_client: Any | None = None
        self._live_music_client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is required for transcription/translation")
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @property
    def tts_client(self) -> Any:
        if self._tts_client is None:
            from google import genai

            if self.tts_backend == "vertex":
                if not self.vertex_api_key:
                    raise RuntimeError("VERTEX_API_KEY is required for Vertex AI TTS")
                self._tts_client = genai.Client(vertexai=True, api_key=self.vertex_api_key)
            else:
                if not self.api_key:
                    raise RuntimeError("GEMINI_API_KEY is required for Gemini TTS")
                self._tts_client = genai.Client(api_key=self.api_key)
        return self._tts_client

    @property
    def live_music_client(self) -> Any:
        if self._live_music_client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is required for live music generation")
            from google import genai
            from google.genai import types

            self._live_music_client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(api_version="v1alpha"),
            )
        return self._live_music_client

    def _wait_until_active(self, uploaded_file: Any) -> Any:
        state = getattr(uploaded_file, "state", None)
        state_name = getattr(state, "name", state)
        deadline = time.monotonic() + self.file_activation_timeout_seconds
        while state_name in (None, "PROCESSING"):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Uploaded file activation timed out after {self.file_activation_timeout_seconds:.0f}s: {state_name or 'PROCESSING'}"
                )
            time.sleep(self.poll_interval_seconds)
            uploaded_file = self.client.files.get(name=uploaded_file.name)
            state = getattr(uploaded_file, "state", None)
            state_name = getattr(state, "name", state)
        if state_name not in ("ACTIVE", None):
            raise RuntimeError(f"Uploaded file is not ready: {state_name}")
        return uploaded_file

    def transcribe_audio(self, audio_path: Path, model: str, project_type: str = "video") -> RawTranscriptDocument:
        uploaded = self.client.files.upload(
            file=str(audio_path),
            config={"mime_type": "audio/wav"},
        )
        uploaded = self._wait_until_active(uploaded)
        profile_hint = ""
        if str(project_type).strip().lower() == "movie":
            profile_hint = """
- This is a movie or series clip. Prioritize character-consistent diarization across cuts.
- Keep the speaker inventory stable across the whole clip. Do not create a new speaker id just because the camera angle changes.
- Use the same speaker id every time the same character voice returns.
"""
        prompt = f"""
You are producing sentence-level JSON transcription for a dubbing pipeline.
Return only valid JSON.

Requirements:
- Segment at sentence boundaries whenever possible.
- Detect distinct speakers and keep speaker labels stable across the whole file.
- speaker must be a stable id like spk_1, spk_2, narrator. Reuse the same id every time the same person speaks.
- Infer speaker_gender as male, female, or unknown from the voice when reasonably clear.
- Keep emotion consistent with how the line is delivered and preserve continuity across nearby lines.
- Return integer millisecond timestamps for start_ms and end_ms.
- source_text must be the original spoken sentence only.
- emotion must be exactly one of: happy, sad, angry, neutral.
- Do not invent non-speech text. If there is no spoken dialogue, omit it from the transcription output.
- Do not merge unrelated sentences into one segment unless absolutely unavoidable.
{profile_hint}
"""
        schema = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "segments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "speaker": {"type": "string"},
                            "start_ms": {"type": "integer"},
                            "end_ms": {"type": "integer"},
                            "source_text": {"type": "string"},
                            "speaker_gender": {
                                "type": "string",
                                "enum": ["male", "female", "unknown"],
                            },
                            "emotion": {
                                "type": "string",
                                "enum": ["happy", "sad", "angry", "neutral"],
                            },
                        },
                        "required": ["speaker", "start_ms", "end_ms", "source_text", "speaker_gender", "emotion"],
                    },
                },
            },
            "required": ["summary", "segments"],
        }
        response = self._generate_content_with_retry(
            client=self.client,
            model=model,
            contents=[prompt, uploaded],
            config={
                "response_mime_type": "application/json",
                "response_json_schema": schema,
            },
        )
        payload = json.loads(response.text)
        payload["model"] = model
        return RawTranscriptDocument.from_dict(payload)

    def translate_segments(
        self,
        segments_payload: Sequence[dict[str, str | int]],
        model: str,
        allowed_tags: Sequence[str],
    ) -> list[TranslationRecord]:
        mood_tag_list = ", ".join(f"[{tag}]" for tag in sorted(MOOD_TAGS))
        nonverbal_tag_list = ", ".join(f"[{tag}]" for tag in sorted(NONVERBAL_TAGS))
        schema = {
            "type": "object",
            "properties": {
                "segments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "kk_text": {"type": "string"},
                            "lead_tag": {"type": "string"},
                            "extra_tag": {"type": ["string", "null"]},
                            "speaker_hint": {"type": "string"},
                        },
                        "required": ["id", "kk_text", "lead_tag", "extra_tag", "speaker_hint"],
                    },
                }
            },
            "required": ["segments"],
        }

        translations: list[TranslationRecord] = []
        batch_size = 50
        for start in range(0, len(segments_payload), batch_size):
            batch = segments_payload[start : start + batch_size]
            prompt = f"""
Translate each segment into natural dub-ready Kazakh.
Return only JSON.

Rules:
- Preserve the full meaning and as much source detail as possible in natural spoken Kazakh.
- Do not summarize, shorten, simplify, or omit any meaningful clause just to make the line shorter.
- target_ms is context only. It is not permission to drop information from the source.
- You may adapt word order or grammar for natural Kazakh speech, but keep all important content that is present in the source.
- Do not add explanatory words or new facts that were not in the source.
- Preserve critical entities, names, numbers, and claims.
- Do not include timestamps in kk_text.
- Choose lead_tag only from this mood tag set: {mood_tag_list}
- Choose extra_tag only from this non-verbal tag set or null: {nonverbal_tag_list}
- Use English tag names only and do not include brackets in lead_tag or extra_tag.
- Keep one lead mood tag and at most one extra non-verbal tag.
- Return speaker_hint as a stable English snake_case semantic speaker tag for the dubbed voice.
- speaker_hint must identify who should speak this segment in the dub, not just the diarized narrator.
- If a segment includes direct speech or a clause like "girl said", "mother replied", "John asked", assign speaker_hint to that character.
- If the segment is pure narration with no one directly speaking, use speaker_hint="narrator".
- Keep speaker_hint stable across the whole sequence. Good examples: narrator, john, girl, mother, waiter.
- raw_speaker_label is only a hint and may be wrong; override it when the sentence meaning indicates another speaker.
- Preserve every segment id exactly.

Segments JSON:
{json.dumps(batch, ensure_ascii=False)}
"""
            response = self._generate_content_with_retry(
                client=self.client,
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": schema,
                },
            )
            payload = json.loads(response.text)
            translations.extend(TranslationRecord.from_dict(item) for item in payload["segments"])
        return translations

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
        schema = {
            "type": "object",
            "properties": {
                "kk_text": {"type": "string"},
            },
            "required": ["kk_text"],
        }
        prompt = f"""
Rewrite this Kazakh dubbing line so it can be spoken naturally within about {target_ms} milliseconds.
Return only JSON.

Rules:
- Keep the same meaning as closely as possible.
- Be shorter and tighter than the current Kazakh line.
- Output no more than {max_words} words.
- Output no more than {max_chars} characters.
- Preserve critical names, numbers, and factual claims.
- Do not add explanation.
- If the full sentence cannot fit, keep only the core claim in natural spoken Kazakh.
- Output plain Kazakh text only, without tags or timestamps.

Source text:
{source_text}

Current Kazakh dubbing:
{current_kk_text}
"""
        response = self._generate_content_with_retry(
            client=self.client,
            model=model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": schema,
            },
        )
        payload = json.loads(response.text)
        return str(payload["kk_text"]).strip()

    def plan_background_audio(
        self,
        *,
        summary: str,
        segments_payload: Sequence[dict[str, str | int | list[str]]],
        model: str,
        max_cues: int,
    ) -> list[BackgroundAudioCuePlan]:
        if not segments_payload or max_cues <= 0:
            return []
        schema = {
            "type": "object",
            "properties": {
                "cues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["music", "ambience", "sfx"]},
                            "start_ms": {"type": "integer"},
                            "end_ms": {"type": "integer"},
                            "prompt_en": {"type": "string"},
                            "gain_db": {"type": "number"},
                        },
                        "required": ["kind", "start_ms", "end_ms", "prompt_en", "gain_db"],
                    },
                }
            },
            "required": ["cues"],
        }
        prompt = f"""
Plan optional non-speech background audio cues for a dubbed video.
Return only JSON.

Rules:
- Create at most {max_cues} cues.
- Use cues sparingly. It is valid to return an empty list.
- Each cue must align to the provided segment boundaries and must be no longer than 30000 ms.
- Use kind="music" for instrumental score, kind="ambience" for room tone/environment, and kind="sfx" for short accent effects.
- prompt_en must be concise US English and ready for audio generation.
- For music, always request instrumental only, no vocals, no lyrics, no speech.
- For ambience and sfx, never request speech, vocals, or lyrics.
- gain_db should usually be between -24 and -8. Keep music quieter than speech.
- Prefer cues that improve mood, setting, or impact without clutter.

Video summary:
{summary}

Segment context JSON:
{json.dumps(segments_payload, ensure_ascii=False)}
"""
        response = self._generate_content_with_retry(
            client=self.client,
            model=model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": schema,
            },
        )
        payload = json.loads(response.text)
        return [BackgroundAudioCuePlan.from_dict(item) for item in payload.get("cues", [])]

    def generate_background_audio_to_file(
        self,
        *,
        prompt_en: str,
        kind: str,
        model: str,
        output_path: Path,
    ) -> None:
        prompt = self._build_background_prompt(prompt_en=prompt_en, kind=kind)
        response = None
        data = None
        mime_type = ""
        if self._is_live_music_model(model):
            data, mime_type = self._generate_background_audio_live(prompt=prompt, model=model)
        else:
            for _ in range(3):
                response = self._generate_content_with_retry(
                    client=self.client,
                    model=model,
                    contents=prompt,
                    config={"response_modalities": ["AUDIO"]},
                )
                data, mime_type = self._extract_audio_data(response)
                if data:
                    break
                time.sleep(1.0)
        if not data:
            raise RuntimeError(self._background_audio_failure_message(response=response, model=model))
        self._normalize_background_audio(data=data, mime_type=mime_type, output_path=output_path)

    def generate_image_to_file(
        self,
        *,
        prompt: str,
        aspect_ratio: str,
        model: str,
        output_path: Path,
    ) -> str:
        from google.genai import types

        response = self.client.models.generate_images(
            model=model,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect_ratio,
                output_mime_type="image/png",
                include_rai_reason=True,
                enhance_prompt=True,
            ),
        )
        generated_images = getattr(response, "generated_images", None) or []
        for generated in generated_images:
            image = getattr(generated, "image", None)
            if image is None:
                continue
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(output_path))
            return str(getattr(generated, "enhanced_prompt", "") or prompt)

        reasons = [str(generated.rai_filtered_reason) for generated in generated_images if getattr(generated, "rai_filtered_reason", None)]
        detail = f" RAI: {'; '.join(reasons)}" if reasons else ""
        raise RuntimeError(f"Image generation returned no image.{detail}")

    def synthesize_to_file(
        self,
        text: str,
        voice_name: str,
        model: str,
        output_path: Path,
        fallback_voice_names: Sequence[str] = (),
        *,
        allow_backend_fallback: bool = True,
    ) -> str:
        try:
            return self._synthesize_to_file_once(
                text=text,
                voice_name=voice_name,
                model=model,
                output_path=output_path,
                fallback_voice_names=fallback_voice_names,
            )
        except Exception as exc:
            if not allow_backend_fallback:
                raise
            fallback_backend = self._alternate_tts_backend()
            if not fallback_backend:
                raise
            print(f"[tts retry] backend fallback {self.tts_backend} -> {fallback_backend}", flush=True)
            fallback_service = GeminiService(
                api_key=self.api_key,
                vertex_api_key=self.vertex_api_key,
                tts_backend=fallback_backend,
                poll_interval_seconds=self.poll_interval_seconds,
                tts_min_interval_seconds=self.tts_min_interval_seconds,
                tts_pcm_sample_rate=self.tts_pcm_sample_rate,
            )
            try:
                actual_voice = fallback_service.synthesize_to_file(
                    text,
                    voice_name,
                    model,
                    output_path,
                    fallback_voice_names=fallback_voice_names,
                    allow_backend_fallback=False,
                )
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"{exc}\n[tts backend fallback {self.tts_backend}->{fallback_backend}] {fallback_exc}"
                ) from fallback_exc
            self._adopt_tts_backend_state(fallback_service)
            print(f"[tts retry] backend switched to {self.tts_backend}", flush=True)
            return actual_voice

    def _synthesize_to_file_once(
        self,
        *,
        text: str,
        voice_name: str,
        model: str,
        output_path: Path,
        fallback_voice_names: Sequence[str] = (),
    ) -> str:
        attempts = list(dict.fromkeys(self._tts_attempt_texts(text)))
        voices_to_try = [voice_name, *[item for item in fallback_voice_names if item != voice_name]]
        last_error = "No TTS attempts were made"
        for current_voice in voices_to_try:
            if current_voice != voice_name:
                print(f"[tts retry] voice fallback {voice_name} -> {current_voice}", flush=True)
            for candidate_text in attempts:
                if self.tts_backend == "vertex":
                    for _ in range(4):
                        try:
                            self._enforce_tts_rate_limit()
                            self._synthesize_to_file_inline(
                                text=candidate_text,
                                voice_name=current_voice,
                                model=model,
                                output_path=output_path,
                            )
                            return current_voice
                        except Exception as exc:
                            worker_output = str(exc)
                            last_error = worker_output or f"Vertex TTS failed for voice={current_voice}"
                            if "429 RESOURCE_EXHAUSTED" in worker_output or "'code': 429" in worker_output:
                                delay_seconds = self._extract_retry_delay_seconds(worker_output)
                                print(f"[tts retry] 429 quota; sleeping {delay_seconds:.1f}s", flush=True)
                                time.sleep(delay_seconds)
                                continue
                            print(f"[tts retry] switching fallback text for voice={current_voice}", flush=True)
                            break
                    continue

                with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as handle:
                    handle.write(candidate_text)
                    text_file = Path(handle.name)
                try:
                    for _ in range(4):
                        process: subprocess.Popen[str] | None = None
                        try:
                            self._enforce_tts_rate_limit()
                            child_env = os.environ.copy()
                            child_env["VIDEOAUDAR_TTS_BACKEND"] = self.tts_backend
                            if self.vertex_api_key:
                                child_env["VERTEX_API_KEY"] = self.vertex_api_key
                            if self.tts_pcm_sample_rate:
                                child_env["VIDEOAUDAR_TTS_PCM_SAMPLE_RATE"] = str(self.tts_pcm_sample_rate)
                            process = subprocess.Popen(
                                [
                                    sys.executable,
                                    "-m",
                                    "videoaudar.tts_worker",
                                    "--text-file",
                                    str(text_file),
                                    "--voice-name",
                                    current_voice,
                                    "--model",
                                    model,
                                    "--output-path",
                                    str(output_path),
                                ],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                env=child_env,
                                start_new_session=True,
                            )
                            stdout, stderr = process.communicate(timeout=90)
                            completed = subprocess.CompletedProcess(
                                args=process.args,
                                returncode=process.returncode,
                                stdout=stdout,
                                stderr=stderr,
                            )
                        except subprocess.TimeoutExpired:
                            if process is not None:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.communicate()
                            last_error = f"TTS worker timed out for voice={current_voice}"
                            if self._should_switch_backend_on_timeout():
                                print(
                                    f"[tts retry] timeout voice={current_voice}; switching backend to vertex",
                                    flush=True,
                                )
                                raise RuntimeError(last_error)
                            print(f"[tts retry] timeout voice={current_voice}; retrying with fallback", flush=True)
                            break
                        if completed.returncode == 0:
                            return current_voice
                        worker_output = f"{completed.stdout}\n{completed.stderr}".strip()
                        last_error = worker_output or f"TTS worker failed with exit code {completed.returncode}"
                        if "429 RESOURCE_EXHAUSTED" in worker_output or "'code': 429" in worker_output:
                            delay_seconds = self._extract_retry_delay_seconds(worker_output)
                            print(f"[tts retry] 429 quota; sleeping {delay_seconds:.1f}s", flush=True)
                            time.sleep(delay_seconds)
                            continue
                        print(f"[tts retry] switching fallback text for voice={current_voice}", flush=True)
                        break
                finally:
                    text_file.unlink(missing_ok=True)
        raise RuntimeError(last_error)

    def _alternate_tts_backend(self) -> str:
        current = str(self.tts_backend).strip().lower()
        if current == "vertex":
            return "gemini" if self.api_key else ""
        return "vertex" if self.vertex_api_key else ""

    def _should_switch_backend_on_timeout(self) -> bool:
        current = str(self.tts_backend).strip().lower()
        return current == "gemini" and bool(self.vertex_api_key)

    def _adopt_tts_backend_state(self, fallback_service: "GeminiService") -> None:
        self.tts_backend = fallback_service.tts_backend
        self._tts_client = fallback_service._tts_client
        self._last_tts_request_started_at = fallback_service._last_tts_request_started_at

    def _synthesize_to_file_inline(self, text: str, voice_name: str, model: str, output_path: Path) -> None:
        data = None
        mime_type = ""
        attempts = list(dict.fromkeys(self._tts_attempt_texts(text)))
        last_finish_reason = None
        for candidate_text in attempts:
            if self.tts_backend == "vertex":
                data, mime_type, last_finish_reason = self._stream_tts_audio(candidate_text, voice_name, model)
                if data and self._is_acceptable_finish_reason(last_finish_reason):
                    break
                data = None
                continue

            response = self._generate_content_with_retry(
                client=self.tts_client,
                model=model,
                contents=self._tts_prompt(candidate_text),
                config=self._tts_config(voice_name),
            )
            if response.candidates:
                last_finish_reason = getattr(response.candidates[0], "finish_reason", None)
            data, mime_type = self._extract_audio_data(response)
            if data and self._is_acceptable_finish_reason(last_finish_reason):
                break
            data = None
        if not data:
            raise RuntimeError(f"TTS generation returned no audio parts. finish_reason={last_finish_reason}")
        self._normalize_tts_audio(data=data, mime_type=mime_type, output_path=output_path)

    def _extract_audio_data(self, response: Any) -> tuple[bytes | str | None, str]:
        parts, mime_type = self._extract_audio_parts(response)
        if not parts:
            return None, mime_type
        if all(isinstance(part, bytes) for part in parts):
            return b"".join(part for part in parts if isinstance(part, bytes)), mime_type
        if all(isinstance(part, str) for part in parts):
            return "".join(part for part in parts if isinstance(part, str)), mime_type
        output: list[bytes] = []
        for part in parts:
            if isinstance(part, str):
                output.append(base64.b64decode(part))
            else:
                output.append(part)
        return b"".join(output), mime_type

    def _extract_audio_part(self, response: Any) -> tuple[bytes | str | None, str]:
        parts, mime_type = self._extract_audio_parts(response)
        if not parts:
            return None, mime_type
        return parts[0], mime_type

    def _extract_audio_parts(self, response: Any) -> tuple[list[bytes | str], str]:
        output: list[bytes | str] = []
        mime_type = ""

        def append_payload(data: bytes | str | None, current_mime_type: Any) -> None:
            nonlocal mime_type
            if not data:
                return
            output.append(data)
            if current_mime_type:
                mime_type = str(current_mime_type)

        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                append_payload(getattr(inline_data, "data", None), getattr(inline_data, "mime_type", None))
        if output:
            return output, mime_type
        parts = getattr(response, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            append_payload(getattr(inline_data, "data", None), getattr(inline_data, "mime_type", None))
        if output:
            return output, mime_type
        server_content = getattr(response, "server_content", None)
        audio_chunks = getattr(server_content, "audio_chunks", None) or getattr(response, "audio_chunks", None) or []
        for chunk in audio_chunks:
            append_payload(getattr(chunk, "data", None), getattr(chunk, "mime_type", None))
        return output, mime_type

    def _generate_background_audio_live(self, *, prompt: str, model: str) -> tuple[bytes | None, str]:
        try:
            return asyncio.run(self._generate_background_audio_live_async(prompt=prompt, model=model))
        except RuntimeError as exc:
            if "asyncio.run() cannot be called" not in str(exc):
                raise
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._generate_background_audio_live_async(prompt=prompt, model=model))
        finally:
            loop.close()

    async def _generate_background_audio_live_async(self, *, prompt: str, model: str) -> tuple[bytes | None, str]:
        from google.genai import types

        chunks: list[bytes] = []
        mime_type = ""
        async with self.live_music_client.aio.live.music.connect(model=model) as session:
            await session.set_weighted_prompts([types.WeightedPrompt(text=prompt, weight=1.0)])
            await session.play()
            stream = session.receive().__aiter__()
            max_wait_seconds = 20.0
            first_chunk_timeout = 10.0
            followup_timeout = 2.0
            deadline = time.monotonic() + max_wait_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                timeout = followup_timeout if chunks else first_chunk_timeout
                timeout = min(timeout, remaining)
                try:
                    message = await asyncio.wait_for(anext(stream), timeout=timeout)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    break
                parts, current_mime_type = self._extract_audio_parts(message)
                if current_mime_type:
                    mime_type = current_mime_type
                for part in parts:
                    if isinstance(part, str):
                        chunks.append(base64.b64decode(part))
                    else:
                        chunks.append(part)
                if getattr(message, "filtered_prompt", None):
                    break
            try:
                await session.stop()
            except Exception:
                pass
        return b"".join(chunks) or None, mime_type

    def _is_live_music_model(self, model: str) -> bool:
        normalized = model.lower()
        return "lyria-realtime" in normalized

    def _background_audio_failure_message(self, *, response: Any, model: str) -> str:
        details: list[str] = [f"model={model}"]
        if response is not None:
            finish_reason = self._extract_finish_reason(response)
            if finish_reason is not None:
                details.append(f"finish_reason={finish_reason}")
            prompt_feedback = getattr(response, "prompt_feedback", None)
            block_reason = getattr(prompt_feedback, "block_reason", None)
            if block_reason is not None:
                details.append(f"block_reason={block_reason}")
            block_reason_message = getattr(prompt_feedback, "block_reason_message", None)
            if block_reason_message:
                details.append(f"block_reason_message={block_reason_message}")
            response_text = getattr(response, "text", None)
            if response_text:
                compact_text = re.sub(r"\s+", " ", str(response_text)).strip()
                details.append(f"text={compact_text[:200]}")
        return "Background audio generation returned no audio parts" + (
            f" ({', '.join(details)})" if details else ""
        )

    def _stream_tts_audio(self, text: str, voice_name: str, model: str) -> tuple[bytes | None, str, Any]:
        chunks: list[bytes] = []
        mime_type = ""
        last_finish_reason = None
        for response in self.tts_client.models.generate_content_stream(
            model=model,
            contents=self._tts_prompt(text),
            config=self._tts_config(voice_name),
        ):
            parts, current_mime_type = self._extract_audio_parts(response)
            if current_mime_type:
                mime_type = current_mime_type
            for data in parts:
                if isinstance(data, str):
                    chunks.append(base64.b64decode(data))
                else:
                    chunks.append(data)
            finish_reason = self._extract_finish_reason(response)
            if finish_reason is not None:
                last_finish_reason = finish_reason
        return b"".join(chunks) or None, mime_type, last_finish_reason

    def _tts_config(self, voice_name: str) -> dict[str, Any]:
        return {
            "response_modalities": ["AUDIO"],
            "speech_config": {
                "language_code": "kk-KZ",
                "voice_config": {
                    "prebuilt_voice_config": {
                        "voice_name": voice_name,
                    }
                },
            },
        }

    def _tts_prompt(self, transcript_text: str) -> str:
        style_instructions, rendered_text = self._prepare_tts_prompt_input(transcript_text)
        instruction_text = " ".join(
            [
                "Speak in Kazakh at normal 1x conversational speed.",
                "Keep pauses short.",
                "Do not slow down, drag syllables, or over-act punctuation.",
                *style_instructions,
                "Read only the following transcript exactly as written.",
            ]
        )
        return (
            f"{instruction_text}\n"
            f"{rendered_text}"
        )

    def _prepare_tts_prompt_input(self, transcript_text: str) -> tuple[list[str], str]:
        normalized = re.sub(r"\s+", " ", transcript_text.strip())
        if not normalized:
            return [], ""

        raw_tags = [match.lower() for match in re.findall(r"\[([^\]]+)\]", normalized)]
        body = re.sub(r"\[[^\]]+\]\s*", "", normalized).strip()

        style_instructions: list[str] = []
        trailing_action_tags: list[str] = []
        for tag in raw_tags:
            if tag in MOOD_STYLE_HINTS and MOOD_STYLE_HINTS[tag] not in style_instructions:
                style_instructions.append(MOOD_STYLE_HINTS[tag])
            elif tag in DELIVERY_STYLE_HINTS and DELIVERY_STYLE_HINTS[tag] not in style_instructions:
                style_instructions.append(DELIVERY_STYLE_HINTS[tag])
            elif tag in INLINE_ACTION_TAGS:
                trailing_action_tags.append(f"[{tag}]")

        rendered_text = body
        if trailing_action_tags:
            rendered_text = f"{body} {' '.join(trailing_action_tags)}".strip()
        return style_instructions, rendered_text or normalized

    def _build_background_prompt(self, *, prompt_en: str, kind: str) -> str:
        cleaned_prompt = re.sub(r"\s+", " ", prompt_en.strip())
        if kind == "music":
            suffix = "Instrumental only. No vocals, no lyrics, no speech."
        elif kind == "ambience":
            suffix = "Environmental ambience only. No speech, no vocals, no lyrics."
        else:
            suffix = "Short cinematic sound effect only. No speech, no vocals, no lyrics."
        return f"{cleaned_prompt} {suffix}".strip()

    def _normalize_background_audio(self, *, data: bytes | str, mime_type: str, output_path: Path) -> None:
        raw_bytes = base64.b64decode(data) if isinstance(data, str) else data
        self._transcode_audio_bytes(raw_bytes=raw_bytes, mime_type=mime_type, output_path=output_path, channels=2, sample_rate=48_000)

    def _normalize_tts_audio(self, *, data: bytes | str, mime_type: str, output_path: Path) -> None:
        raw_bytes = base64.b64decode(data) if isinstance(data, str) else data
        if not raw_bytes:
            raise RuntimeError("TTS audio payload is empty")
        if self._looks_like_container_audio(raw_bytes, mime_type):
            self._transcode_audio_bytes(
                raw_bytes=raw_bytes,
                mime_type=mime_type,
                output_path=output_path,
                channels=1,
                sample_rate=24_000,
            )
            return
        sample_rate = self._audio_sample_rate_for_mime(mime_type) or self._default_tts_sample_rate()
        bits_per_sample = self._audio_bits_per_sample_for_mime(mime_type) or 16
        channel_count = self._audio_channel_count_for_mime(mime_type) or 1
        if bits_per_sample % 8 != 0:
            raise RuntimeError(f"Unsupported PCM bit depth in mime type: {mime_type}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as handle:
            handle.setnchannels(channel_count)
            handle.setsampwidth(bits_per_sample // 8)
            handle.setframerate(sample_rate)
            handle.writeframes(raw_bytes)

    def _transcode_audio_bytes(
        self,
        *,
        raw_bytes: bytes,
        mime_type: str,
        output_path: Path,
        channels: int,
        sample_rate: int,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = self._audio_suffix_for_mime(mime_type, raw_bytes=raw_bytes)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(raw_bytes)
            temp_input = Path(handle.name)
        try:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(temp_input),
                    "-ac",
                    str(channels),
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(output_path),
                ]
            )
        finally:
            temp_input.unlink(missing_ok=True)

    def _audio_suffix_for_mime(self, mime_type: str, *, raw_bytes: bytes | None = None) -> str:
        normalized, _ = self._parse_audio_mime_type(mime_type)
        if not normalized and raw_bytes:
            if raw_bytes.startswith(b"RIFF"):
                normalized = "audio/wav"
            elif raw_bytes.startswith(b"ID3"):
                normalized = "audio/mpeg"
        return {
            "audio/mpeg": ".mp3",
            "audio/mp3": ".mp3",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
        }.get(normalized, ".bin")

    def _looks_like_container_audio(self, raw_bytes: bytes, mime_type: str) -> bool:
        normalized, _ = self._parse_audio_mime_type(mime_type)
        if normalized in {"audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav"}:
            return True
        return raw_bytes.startswith((b"RIFF", b"ID3", b"OggS", b"fLaC"))

    def _default_tts_sample_rate(self) -> int:
        if self.tts_pcm_sample_rate:
            return self.tts_pcm_sample_rate
        return 24_000

    def _audio_bits_per_sample_for_mime(self, mime_type: str) -> int | None:
        normalized, _ = self._parse_audio_mime_type(mime_type)
        if not normalized.startswith("audio/l"):
            return None
        try:
            return int(normalized.split("/l", 1)[1])
        except ValueError:
            return None

    def _audio_sample_rate_for_mime(self, mime_type: str) -> int | None:
        _, params = self._parse_audio_mime_type(mime_type)
        rate = params.get("rate") or params.get("sample_rate") or params.get("samplerate")
        if not rate:
            return None
        try:
            return max(1, int(float(rate)))
        except ValueError:
            return None

    def _audio_channel_count_for_mime(self, mime_type: str) -> int | None:
        _, params = self._parse_audio_mime_type(mime_type)
        channels = params.get("channels")
        if not channels:
            return None
        try:
            return max(1, int(channels))
        except ValueError:
            return None

    def _parse_audio_mime_type(self, mime_type: str) -> tuple[str, dict[str, str]]:
        parts = [part.strip().lower() for part in mime_type.split(";") if part.strip()]
        if not parts:
            return "", {}
        params: dict[str, str] = {}
        for part in parts[1:]:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            params[key.strip()] = value.strip().strip('"')
        return parts[0], params

    def _tts_attempt_texts(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text.strip())
        tags = [match.lower() for match in re.findall(r"\[([^\]]+)\]", normalized)]
        body_without_tags = re.sub(r"\[[^\]]+\]\s*", "", normalized).strip()
        trailing_tags_removed = re.sub(r"\s+(\[[^\]]+\]\s*)+$", "", normalized).strip()
        mood_only = None
        for tag in tags:
            if tag in MOOD_TAGS:
                mood_only = f"[{tag}] {body_without_tags}".strip()
                break
        nonverbal_only = None
        for tag in tags:
            if tag in NONVERBAL_TAGS:
                nonverbal_only = f"[{tag}] {body_without_tags}".strip()
                break

        def simplify(value: str | None) -> str | None:
            if not value:
                return None
            return (
                value.replace("«", '"')
                .replace("»", '"')
                .replace("—", "-")
                .replace("–", "-")
                .replace("’", "'")
            )

        attempts = [
            normalized,
            simplify(normalized),
            trailing_tags_removed,
            mood_only,
            simplify(mood_only),
            simplify(trailing_tags_removed),
            nonverbal_only,
            body_without_tags,
            simplify(body_without_tags),
        ]
        return [attempt for attempt in attempts if attempt]

    def _extract_finish_reason(self, response: Any) -> Any:
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason is not None:
                return finish_reason
        return None

    def _is_acceptable_finish_reason(self, finish_reason: Any) -> bool:
        if finish_reason is None:
            return True
        normalized = str(getattr(finish_reason, "name", finish_reason)).upper()
        if "." in normalized:
            normalized = normalized.rsplit(".", 1)[-1]
        return normalized in {"STOP", "FINISH_REASON_UNSPECIFIED", "UNSPECIFIED"}

    def _generate_content_with_retry(self, *, client: Any, model: str, contents: Any, config: dict[str, Any], max_attempts: int = 8) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return self._generate_content_with_timeout(client=client, model=model, contents=contents, config=config)
            except Exception as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                message = str(exc)
                is_quota_error = status_code == 429 or "429 RESOURCE_EXHAUSTED" in message or "'code': 429" in message
                is_timeout_error = isinstance(exc, TimeoutError) or "Gemini request timed out" in message
                if (not is_quota_error and not is_timeout_error) or attempt == max_attempts:
                    raise
                delay_seconds = 5.0 if is_timeout_error else self._extract_retry_delay_seconds(message)
                time.sleep(delay_seconds)
        if last_error is not None:
            raise last_error
        raise RuntimeError("generate_content retry loop exited unexpectedly")

    def _extract_retry_delay_seconds(self, message: str) -> float:
        patterns = [
            r"Please retry in ([0-9.]+)s",
            r"'retryDelay': '([0-9.]+)s'",
        ]
        for pattern in patterns:
            match = re.search(pattern, message)
            if match:
                return max(2.0, float(match.group(1)) + 2.0)
        return 30.0

    def _enforce_tts_rate_limit(self) -> None:
        if self.tts_min_interval_seconds <= 0:
            return
        now = time.monotonic()
        wait_seconds = self.tts_min_interval_seconds - (now - self._last_tts_request_started_at)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        self._last_tts_request_started_at = time.monotonic()

    def _generate_content_with_timeout(self, *, client: Any, model: str, contents: Any, config: dict[str, Any], timeout_seconds: int = 90) -> Any:
        if threading.current_thread() is not threading.main_thread():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    client.models.generate_content,
                    model=model,
                    contents=contents,
                    config=config,
                )
                try:
                    return future.result(timeout=timeout_seconds)
                except concurrent.futures.TimeoutError as exc:
                    raise TimeoutError(f"Gemini request timed out after {timeout_seconds}s") from exc

        previous_handler = signal.getsignal(signal.SIGALRM)

        def _handle_timeout(signum: int, frame: Any) -> None:
            raise TimeoutError(f"Gemini request timed out after {timeout_seconds}s")

        signal.signal(signal.SIGALRM, _handle_timeout)
        signal.alarm(timeout_seconds)
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)
