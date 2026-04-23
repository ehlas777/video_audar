from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .gemini import GeminiService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="videoaudar.tts_worker")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--voice-name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    pcm_sample_rate = os.environ.get("VIDEOAUDAR_TTS_PCM_SAMPLE_RATE")
    service = GeminiService(
        tts_backend=os.environ.get("VIDEOAUDAR_TTS_BACKEND", "gemini"),
        tts_pcm_sample_rate=int(pcm_sample_rate) if pcm_sample_rate else None,
    )
    text = args.text_file.read_text(encoding="utf-8")
    service._synthesize_to_file_inline(
        text=text,
        voice_name=args.voice_name,
        model=args.model,
        output_path=args.output_path,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise
