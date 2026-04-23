from __future__ import annotations

from pathlib import Path

from videoaudar import cli


def test_main_prints_hint_when_background_audio_is_disabled(tmp_path: Path, capsys, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    output_dir = tmp_path / "out"

    def fake_run(self, input_path: Path, output_path: Path):
        output_path.mkdir(parents=True, exist_ok=True)
        final_path = output_path / "final.mp4"
        final_path.write_bytes(b"video")
        return None, final_path

    monkeypatch.setattr(cli.PipelineRunner, "run", fake_run)

    exit_code = cli.main(["run", str(input_video), "--output-dir", str(output_dir)])

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "--enable-background-audio" in stdout


def test_main_skips_hint_when_background_audio_is_enabled(tmp_path: Path, capsys, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    output_dir = tmp_path / "out"

    def fake_run(self, input_path: Path, output_path: Path):
        output_path.mkdir(parents=True, exist_ok=True)
        final_path = output_path / "final.mp4"
        final_path.write_bytes(b"video")
        return None, final_path

    monkeypatch.setattr(cli.PipelineRunner, "run", fake_run)

    exit_code = cli.main(
        ["run", str(input_video), "--output-dir", str(output_dir), "--enable-background-audio"]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "--enable-background-audio" not in stdout


def test_serve_command_invokes_editor(tmp_path: Path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    output_dir = tmp_path / "out"
    captured: dict[str, object] = {}

    def fake_serve_editor(*, input_video: Path, output_dir: Path, settings, host: str, port: int, open_browser: bool) -> None:
        captured["input_video"] = input_video
        captured["output_dir"] = output_dir
        captured["host"] = host
        captured["port"] = port
        captured["open_browser"] = open_browser
        captured["image_model"] = settings.image_model

    monkeypatch.setattr(cli, "serve_editor", fake_serve_editor)

    exit_code = cli.main(
        [
            "serve",
            str(input_video),
            "--output-dir",
            str(output_dir),
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--no-open-browser",
        ]
    )

    assert exit_code == 0
    assert captured == {
        "input_video": input_video,
        "output_dir": output_dir,
        "host": "0.0.0.0",
        "port": 9000,
        "open_browser": False,
        "image_model": "imagen-3.0-generate-002",
    }


def test_serve_command_allows_opening_editor_without_initial_video(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "workspace"
    captured: dict[str, object] = {}

    def fake_serve_editor(*, input_video, output_dir: Path, settings, host: str, port: int, open_browser: bool) -> None:
        captured["input_video"] = input_video
        captured["output_dir"] = output_dir
        captured["host"] = host
        captured["port"] = port
        captured["open_browser"] = open_browser

    monkeypatch.setattr(cli, "serve_editor", fake_serve_editor)

    exit_code = cli.main(["serve", "--output-dir", str(output_dir)])

    assert exit_code == 0
    assert captured == {
        "input_video": None,
        "output_dir": output_dir,
        "host": "127.0.0.1",
        "port": 8765,
        "open_browser": True,
    }
