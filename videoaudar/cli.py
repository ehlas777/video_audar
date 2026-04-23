from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .editor import serve_editor
from .pipeline import PipelineRunner, RunSettings


PLACEHOLDER_INPUTS = {"INPUT.mp4", "input.mp4", "VIDEO.mp4", "video.mp4"}


def _candidate_media_files(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for pattern in ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.webm"):
        candidates.extend(root.glob(pattern))
    return sorted(path for path in candidates if path.is_file())


def _validate_input_video(path: str | Path) -> Path:
    path = Path(path)
    resolved = path.expanduser()
    if resolved.exists():
        if not resolved.is_file():
            raise argparse.ArgumentTypeError(f"Input path is not a file: {path}")
        return resolved
    if path.name in PLACEHOLDER_INPUTS:
        cwd = Path.cwd()
        candidates = _candidate_media_files(cwd)
        suggestion = ""
        if candidates:
            suggestion = f"\nExample in this folder: {candidates[0].name}"
        raise argparse.ArgumentTypeError(
            f"Replace placeholder input name '{path.name}' with a real video filename.{suggestion}"
        )
    if not resolved.exists():
        cwd = Path.cwd()
        candidates = _candidate_media_files(cwd)
        suggestion = ""
        if candidates:
            suggestion = "\nAvailable video files here:\n" + "\n".join(f"  - {candidate.name}" for candidate in candidates[:5])
        raise argparse.ArgumentTypeError(f"Input video not found: {path}{suggestion}")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="videoaudar")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the dubbing pipeline on a single video.")
    run_parser.add_argument("input_video", type=_validate_input_video)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--transcription-model", default="gemini-3-flash-preview")
    run_parser.add_argument("--translation-model", default="gemini-3-flash-preview")
    run_parser.add_argument("--tts-model", default="gemini-3.1-flash-tts-preview")
    run_parser.add_argument("--tts-backend", choices=["gemini", "vertex"], default="")
    run_parser.add_argument("--tts-pcm-sample-rate", type=int, default=0, help="Override raw PCM TTS sample rate when backend metadata omits it, e.g. 44100 or 48000.")
    run_parser.add_argument("--voices", default="Zephyr,Puck,Kore,Aoede,Charon,Leda")
    run_parser.add_argument("--force", action="store_true")
    run_parser.add_argument("--tts-min-interval-seconds", type=float, default=7.0)
    run_parser.add_argument("--voice", default="", help="Override the TTS voice name. Best used with --segment-id for single-segment retries.")
    run_parser.add_argument(
        "--enable-background-audio",
        action="store_true",
        help="Generate and mix background music/effects into the final video.",
    )
    run_parser.add_argument("--background-model", default="lyria-3-clip-preview")
    run_parser.add_argument("--background-max-cues", type=int, default=8)
    run_parser.add_argument(
        "--segment-id",
        dest="segment_ids",
        action="append",
        default=[],
        help="Regenerate TTS and rerender only the specified transcript segment id. Repeat for multiple ids.",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the web editor for transcript and segment editing.")
    serve_parser.add_argument("input_video", nargs="?", type=_validate_input_video)
    serve_parser.add_argument("--output-dir", type=Path, required=True)
    serve_parser.add_argument("--transcription-model", default="gemini-3-flash-preview")
    serve_parser.add_argument("--translation-model", default="gemini-3-flash-preview")
    serve_parser.add_argument("--tts-model", default="gemini-3.1-flash-tts-preview")
    serve_parser.add_argument("--image-model", default="imagen-3.0-generate-002")
    serve_parser.add_argument("--tts-backend", choices=["gemini", "vertex"], default="")
    serve_parser.add_argument("--tts-pcm-sample-rate", type=int, default=0)
    serve_parser.add_argument("--voices", default="Zephyr,Puck,Kore,Aoede,Charon,Leda")
    serve_parser.add_argument("--tts-min-interval-seconds", type=float, default=7.0)
    serve_parser.add_argument("--enable-background-audio", action="store_true")
    serve_parser.add_argument("--background-model", default="lyria-3-clip-preview")
    serve_parser.add_argument("--background-max-cues", type=int, default=8)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--no-open-browser", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.tts_min_interval_seconds < 7.0:
            print(
                f"[info] clamping --tts-min-interval-seconds from {args.tts_min_interval_seconds} to 7.0 to avoid 429",
                flush=True,
            )
        settings = RunSettings(
            transcription_model=args.transcription_model,
            translation_model=args.translation_model,
            tts_model=args.tts_model,
            tts_backend=args.tts_backend,
            tts_pcm_sample_rate=args.tts_pcm_sample_rate,
            voice_cycle=tuple(part.strip() for part in args.voices.split(",") if part.strip()),
            force=args.force,
            tts_min_interval_seconds=args.tts_min_interval_seconds,
            voice_name=args.voice.strip(),
            enable_background_audio=args.enable_background_audio,
            background_model=args.background_model,
            background_max_cues=args.background_max_cues,
            segment_ids=tuple(dict.fromkeys(segment_id.strip() for segment_id in args.segment_ids if segment_id.strip())),
        )
        if not settings.enable_background_audio:
            print(
                "[info] background audio is disabled; pass --enable-background-audio to add music/effects",
                flush=True,
            )
        runner = PipelineRunner(settings=settings)
        _, final_path = runner.run(args.input_video, args.output_dir)
        if final_path is not None:
            print(final_path)
        elif settings.segment_ids:
            for segment_id in settings.segment_ids:
                print(args.output_dir.resolve() / "segments" / "rendered" / f"{segment_id}.mp4")
        return 0
    if args.command == "serve":
        if args.tts_min_interval_seconds < 7.0:
            print(
                f"[info] clamping --tts-min-interval-seconds from {args.tts_min_interval_seconds} to 7.0 to avoid 429",
                flush=True,
            )
        settings = RunSettings(
            transcription_model=args.transcription_model,
            translation_model=args.translation_model,
            tts_model=args.tts_model,
            image_model=args.image_model,
            tts_backend=args.tts_backend,
            tts_pcm_sample_rate=args.tts_pcm_sample_rate,
            voice_cycle=tuple(part.strip() for part in args.voices.split(",") if part.strip()),
            tts_min_interval_seconds=args.tts_min_interval_seconds,
            enable_background_audio=args.enable_background_audio,
            background_model=args.background_model,
            background_max_cues=args.background_max_cues,
        )
        serve_editor(
            input_video=args.input_video,
            output_dir=args.output_dir,
            settings=settings,
            host=args.host,
            port=args.port,
            open_browser=not args.no_open_browser,
        )
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2
