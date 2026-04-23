from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import videoaudar.gemini as gemini_module
from videoaudar.gemini import GeminiService


class _FakeStreamModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.finish_reason = None
        self.mime_type = "audio/L16;rate=24000"

    def generate_content_stream(self, *, model: str, contents: str, config: dict[str, object]):
        self.calls.append({"model": model, "contents": contents, "config": config})
        chunk = b"\x00\x00\x01\x00\x02\x00\x03\x00"
        yield SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    finish_reason=self.finish_reason,
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=chunk, mime_type=self.mime_type))]
                    )
                )
            ]
        )


class _FakeVertexClient:
    def __init__(self) -> None:
        self.models = _FakeStreamModels()


def _build_wav_bytes(*, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    frame = b"\x00\x00\x01\x00\x02\x00\x03\x00"
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(frame * 400)
    return buffer.getvalue()


def test_vertex_stream_tts_writes_wav(tmp_path: Path) -> None:
    output_path = tmp_path / "sample.wav"
    service = GeminiService(tts_backend="vertex")
    fake_client = _FakeVertexClient()
    service._tts_client = fake_client

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    assert output_path.exists()
    with wave.open(str(output_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 24_000
        assert handle.getnframes() > 0

    assert fake_client.models.calls
    assert fake_client.models.calls[0]["config"]["speech_config"]["language_code"] == "kk-KZ"


def test_vertex_stream_tts_uses_pcm_sample_rate_from_mime_type(tmp_path: Path) -> None:
    output_path = tmp_path / "sample_48k.wav"
    service = GeminiService(tts_backend="vertex")
    fake_client = _FakeVertexClient()
    fake_client.models.mime_type = "audio/L16;rate=48000"
    service._tts_client = fake_client

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    with wave.open(str(output_path), "rb") as handle:
        assert handle.getframerate() == 48_000


def test_vertex_stream_tts_defaults_raw_pcm_to_24k_when_rate_missing(tmp_path: Path) -> None:
    output_path = tmp_path / "sample_default_24k.wav"
    service = GeminiService(tts_backend="vertex")
    fake_client = _FakeVertexClient()
    fake_client.models.mime_type = ""
    service._tts_client = fake_client

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    with wave.open(str(output_path), "rb") as handle:
        assert handle.getframerate() == 24_000


def test_vertex_stream_tts_reads_pcm_bit_depth_from_mime_type(tmp_path: Path) -> None:
    output_path = tmp_path / "sample_l24.wav"
    service = GeminiService(tts_backend="vertex")
    fake_client = _FakeVertexClient()
    fake_client.models.mime_type = "audio/L24;rate=24000"
    fake_client.models.generate_content_stream = lambda **kwargs: iter([  # type: ignore[method-assign]
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    finish_reason=None,
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(
                                    data=b"\x00\x00\x00\x01\x00\x00\x02\x00\x00",
                                    mime_type="audio/L24;rate=24000",
                                )
                            )
                        ]
                    ),
                )
            ]
        )
    ])
    service._tts_client = fake_client

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    with wave.open(str(output_path), "rb") as handle:
        assert handle.getsampwidth() == 3
        assert handle.getframerate() == 24_000


def test_vertex_stream_tts_respects_pcm_sample_rate_override(tmp_path: Path) -> None:
    output_path = tmp_path / "sample_override_44100.wav"
    service = GeminiService(tts_backend="vertex", tts_pcm_sample_rate=44_100)
    fake_client = _FakeVertexClient()
    fake_client.models.mime_type = ""
    service._tts_client = fake_client

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    with wave.open(str(output_path), "rb") as handle:
        assert handle.getframerate() == 44_100


def test_non_vertex_tts_normalizes_wav_payload(tmp_path: Path) -> None:
    output_path = tmp_path / "sample_from_wav.wav"
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=_build_wav_bytes(sample_rate=16_000),
                                mime_type="audio/wav",
                            )
                        )
                    ]
                ),
            )
        ]
    )
    service = GeminiService(api_key="test-key", tts_backend="gemini")
    service._tts_client = object()
    service._generate_content_with_retry = lambda **_: response  # type: ignore[method-assign]

    service._synthesize_to_file_inline(
        text="[serious] Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    with wave.open(str(output_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 24_000
        assert handle.getnframes() > 0


def test_extract_audio_parts_does_not_duplicate_when_response_parts_mirror_candidates() -> None:
    audio_part = SimpleNamespace(
        inline_data=SimpleNamespace(
            data=b"\x00\x00\x01\x00",
            mime_type="audio/L16;rate=24000",
        )
    )
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[audio_part]),
            )
        ],
        parts=[audio_part],
    )
    service = GeminiService(tts_backend="gemini")

    parts, mime_type = service._extract_audio_parts(response)

    assert parts == [b"\x00\x00\x01\x00"]
    assert mime_type == "audio/L16;rate=24000"


def test_extract_audio_parts_reads_live_music_audio_chunks() -> None:
    response = SimpleNamespace(
        server_content=SimpleNamespace(
            audio_chunks=[
                SimpleNamespace(
                    data=b"\x00\x00\x01\x00",
                    mime_type="audio/L16;rate=48000;channels=2",
                )
            ]
        )
    )
    service = GeminiService(tts_backend="gemini")

    parts, mime_type = service._extract_audio_parts(response)

    assert parts == [b"\x00\x00\x01\x00"]
    assert mime_type == "audio/L16;rate=48000;channels=2"


def test_generate_content_timeout_works_from_non_main_thread() -> None:
    calls: list[tuple[str, str, dict[str, object]]] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: dict[str, object]):
            calls.append((model, contents, config))
            return {"ok": True}

    client = SimpleNamespace(models=_FakeModels())
    service = GeminiService(tts_backend="gemini")
    result_holder: dict[str, object] = {}
    error_holder: dict[str, Exception] = {}

    def worker() -> None:
        try:
            result_holder["value"] = service._generate_content_with_timeout(
                client=client,
                model="gemini-test",
                contents="hello",
                config={"response_mime_type": "application/json"},
                timeout_seconds=1,
            )
        except Exception as exc:  # noqa: BLE001
            error_holder["value"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert "value" not in error_holder
    assert result_holder["value"] == {"ok": True}
    assert calls == [("gemini-test", "hello", {"response_mime_type": "application/json"})]


def test_translate_segments_prompt_prefers_full_text_over_shortening() -> None:
    recorded_calls: list[dict[str, object]] = []
    response = SimpleNamespace(
        text=json.dumps(
            {
                "segments": [
                    {
                        "id": "seg_0001",
                        "kk_text": "Толық аударма",
                        "lead_tag": "serious",
                        "extra_tag": None,
                        "speaker_hint": "narrator",
                    }
                ]
            },
            ensure_ascii=False,
        )
    )
    service = GeminiService(api_key="test-key", tts_backend="gemini")
    service._client = object()

    def fake_generate_content_with_retry(**kwargs):
        recorded_calls.append(kwargs)
        return response

    service._generate_content_with_retry = fake_generate_content_with_retry  # type: ignore[method-assign]

    service.translate_segments(
        segments_payload=[
            {
                "id": "seg_0001",
                "raw_speaker_label": "Speaker 1",
                "start_ms": 0,
                "end_ms": 4000,
                "target_ms": 4000,
                "previous_source_text": "",
                "source_text": "Keep every detail from this line.",
                "next_source_text": "",
            }
        ],
        model="gemini-test",
        allowed_tags=("serious",),
    )

    prompt = str(recorded_calls[0]["contents"])
    assert "Preserve the full meaning and as much source detail as possible" in prompt
    assert "Do not summarize, shorten, simplify, or omit any meaningful clause" in prompt
    assert "target_ms is context only" in prompt
    assert "Make kk_text concise enough to fit naturally inside target_ms when spoken." not in prompt


def test_wait_until_active_times_out_when_processing_never_finishes() -> None:
    class _FakeFiles:
        def get(self, *, name: str):
            return SimpleNamespace(name=name, state=SimpleNamespace(name="PROCESSING"))

    service = GeminiService(tts_backend="gemini", poll_interval_seconds=0, file_activation_timeout_seconds=0.01)
    service._client = SimpleNamespace(files=_FakeFiles())

    try:
        service._wait_until_active(SimpleNamespace(name="upload-1", state=SimpleNamespace(name="PROCESSING")))
    except RuntimeError as exc:
        assert "timed out" in str(exc)
    else:
        raise AssertionError("Expected timeout while waiting for uploaded file activation")


def test_generate_background_audio_requests_audio_modality(tmp_path: Path) -> None:
    output_path = tmp_path / "background.wav"
    recorded_call: dict[str, object] = {}
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=_build_wav_bytes(sample_rate=48_000),
                                mime_type="audio/wav",
                            )
                        )
                    ]
                )
            )
        ]
    )
    service = GeminiService(api_key="test-key", tts_backend="gemini")
    service._client = object()

    def fake_generate_content_with_retry(**kwargs):
        recorded_call.update(kwargs)
        return response

    service._generate_content_with_retry = fake_generate_content_with_retry  # type: ignore[method-assign]

    service.generate_background_audio_to_file(
        prompt_en="Gentle instrumental underscore.",
        kind="music",
        model="lyria-3-clip-preview",
        output_path=output_path,
    )

    assert output_path.exists()
    assert recorded_call["config"] == {"response_modalities": ["AUDIO"]}


def test_generate_background_audio_retries_when_clip_returns_no_audio(tmp_path: Path) -> None:
    output_path = tmp_path / "background.wav"
    service = GeminiService(api_key="test-key", tts_backend="gemini")
    service._client = object()
    calls = {"count": 0}

    def fake_generate_content_with_retry(**_kwargs):
        calls["count"] += 1
        if calls["count"] < 2:
            return SimpleNamespace(candidates=[])
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(
                                    data=_build_wav_bytes(sample_rate=48_000),
                                    mime_type="audio/wav",
                                )
                            )
                        ]
                    )
                )
            ]
        )

    service._generate_content_with_retry = fake_generate_content_with_retry  # type: ignore[method-assign]
    original_sleep = gemini_module.time.sleep
    gemini_module.time.sleep = lambda _seconds: None  # type: ignore[assignment]

    try:
        service.generate_background_audio_to_file(
            prompt_en="Gentle instrumental underscore.",
            kind="music",
            model="lyria-3-clip-preview",
            output_path=output_path,
        )
    finally:
        gemini_module.time.sleep = original_sleep  # type: ignore[assignment]

    assert output_path.exists()
    assert calls["count"] == 2


def test_generate_background_audio_falls_back_to_live_music_for_realtime_model(tmp_path: Path) -> None:
    output_path = tmp_path / "background.wav"
    service = GeminiService(api_key="test-key", tts_backend="gemini")
    service._generate_background_audio_live = (  # type: ignore[method-assign]
        lambda *, prompt, model: (_build_wav_bytes(sample_rate=48_000), "audio/wav")
    )

    service.generate_background_audio_to_file(
        prompt_en="Gentle instrumental underscore.",
        kind="music",
        model="models/lyria-realtime-exp",
        output_path=output_path,
    )

    assert output_path.exists()


def test_is_live_music_model_only_matches_realtime() -> None:
    service = GeminiService(tts_backend="gemini")

    assert not service._is_live_music_model("lyria-3-clip-preview")
    assert service._is_live_music_model("models/lyria-realtime-exp")


def test_tts_attempt_texts_remain_finite_with_mood_variants() -> None:
    service = GeminiService(tts_backend="vertex")

    attempts = service._tts_attempt_texts(
        "[serious] Қыз оның сылтауын түсініп, анасын қайта отырғызып, асты бірге бөліп ішуді ұсынды."
    )

    assert len(attempts) < 10
    assert attempts[0].startswith("[serious] Қыз оның сылтауын")
    assert not any(item.startswith("[serious] Қыз анасын") for item in attempts[1:])


def test_vertex_stream_tts_rejects_incomplete_finish_reason(tmp_path: Path) -> None:
    output_path = tmp_path / "sample.wav"
    service = GeminiService(tts_backend="vertex")
    fake_client = _FakeVertexClient()
    fake_client.models.finish_reason = "MAX_TOKENS"
    service._tts_client = fake_client

    try:
        service._synthesize_to_file_inline(
            text="[serious] Бұл сынақ.",
            voice_name="Zephyr",
            model="gemini-3.1-flash-tts-preview",
            output_path=output_path,
        )
    except RuntimeError as exc:
        assert "finish_reason" in str(exc)
    else:
        raise AssertionError("Expected incomplete finish reason to fail")


def test_tts_prompt_moves_mood_tag_into_style_prompt() -> None:
    service = GeminiService(tts_backend="vertex")

    prompt = service._tts_prompt("[serious] Бұл сынақ. [laughs]")

    assert "normal 1x conversational speed" in prompt
    assert "serious, clear tone" in prompt
    assert "drag syllables" in prompt
    assert "\nБұл сынақ. [laughs]" in prompt
    assert "\n[serious]" not in prompt


def test_synthesize_to_file_falls_back_from_gemini_to_vertex(monkeypatch, tmp_path: Path) -> None:
    output_path = tmp_path / "sample.wav"
    service = GeminiService(api_key="gem-key", vertex_api_key="vertex-key", tts_backend="gemini")
    calls: list[str] = []

    def fake_once(self, *, text: str, voice_name: str, model: str, output_path: Path, fallback_voice_names=()):
        calls.append(self.tts_backend)
        if self.tts_backend == "gemini":
            raise RuntimeError("gemini failed")
        output_path.write_bytes(b"ok")
        return voice_name

    monkeypatch.setattr(GeminiService, "_synthesize_to_file_once", fake_once)

    actual_voice = service.synthesize_to_file(
        text="Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    assert actual_voice == "Zephyr"
    assert calls == ["gemini", "vertex"]
    assert service.tts_backend == "vertex"
    assert output_path.exists()


def test_synthesize_to_file_falls_back_from_vertex_to_gemini(monkeypatch, tmp_path: Path) -> None:
    output_path = tmp_path / "sample.wav"
    service = GeminiService(api_key="gem-key", vertex_api_key="vertex-key", tts_backend="vertex")
    calls: list[str] = []

    def fake_once(self, *, text: str, voice_name: str, model: str, output_path: Path, fallback_voice_names=()):
        calls.append(self.tts_backend)
        if self.tts_backend == "vertex":
            raise RuntimeError("vertex failed")
        output_path.write_bytes(b"ok")
        return voice_name

    monkeypatch.setattr(GeminiService, "_synthesize_to_file_once", fake_once)

    actual_voice = service.synthesize_to_file(
        text="Бұл сынақ.",
        voice_name="Zephyr",
        model="gemini-3.1-flash-tts-preview",
        output_path=output_path,
    )

    assert actual_voice == "Zephyr"
    assert calls == ["vertex", "gemini"]
    assert service.tts_backend == "gemini"
    assert output_path.exists()


def test_synthesize_to_file_once_switches_backend_immediately_on_gemini_timeout(monkeypatch, tmp_path: Path) -> None:
    output_path = tmp_path / "sample.wav"
    service = GeminiService(api_key="gem-key", vertex_api_key="vertex-key", tts_backend="gemini")
    popen_calls: list[str] = []

    class _FakeProcess:
        pid = 12345
        args = ["python", "-m", "videoaudar.tts_worker"]
        returncode = 1

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(cmd=self.args, timeout=timeout)
            return ("", "")

    def fake_popen(*args, **kwargs):
        popen_calls.append(kwargs["env"]["VIDEOAUDAR_TTS_BACKEND"])
        return _FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(service, "_enforce_tts_rate_limit", lambda: None)

    try:
        service._synthesize_to_file_once(
            text="Бұл сынақ.",
            voice_name="Puck",
            model="gemini-3.1-flash-tts-preview",
            output_path=output_path,
            fallback_voice_names=("Zephyr",),
        )
    except RuntimeError as exc:
        assert "timed out" in str(exc)
    else:
        raise AssertionError("Expected timeout to abort current backend immediately")

    assert popen_calls == ["gemini"]
    assert service._should_switch_backend_on_timeout() is True
