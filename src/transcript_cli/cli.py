from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

try:
    import yt_dlp  # type: ignore
except Exception:  # pragma: no cover
    yt_dlp = None  # type: ignore

VIDEO_EXTS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".m4v",
    ".avi",
}

AUDIO_EXTS = {
    ".mp3",
    ".m4a",
    ".aac",
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
}

INPUT_DIR = Path("input")
RESULTS_DIR = Path("results")

DEFAULT_MODEL = "medium"
DEFAULT_LANGUAGE = "auto"

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    compute_type: str


class BackRequested(Exception):
    pass


def _truthy_env(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _ensure_dirs() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _list_media_files() -> list[Path]:
    if not INPUT_DIR.exists():
        return []
    media_files = [
        p
        for p in INPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | AUDIO_EXTS)
    ]
    return sorted(media_files, key=lambda p: p.name.lower())


def _fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(seconds + 0.5)
    hh = total // 3600
    mm = (total % 3600) // 60
    ss = total % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _safe_stem(stem: str) -> str:
    s = stem.strip()
    if not s:
        raise ValueError("empty name")
    if s in {".", ".."}:
        raise ValueError("invalid name")
    if any(sep in s for sep in ("/", "\\", "\0")):
        raise ValueError("name contains path separator")
    # Reject surrogate-escaped bytes (common when the terminal/input encoding is broken).
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in s):
        raise ValueError("name contains invalid characters (surrogates)")
    try:
        s.encode("utf-8", errors="strict")
    except UnicodeEncodeError as e:
        raise ValueError(f"name is not valid UTF-8: {e}") from e
    return s


def _sanitize_component(raw: str) -> str:
    """
    Sanitize a single path component for cross-platform friendliness.
    Keeps Unicode, but removes surrogates/control chars and replaces common
    filesystem-invalid characters with '_'.
    """
    s = raw.strip()
    if not s:
        return ""
    # Windows-disallowed characters (also annoying cross-platform).
    invalid = set('<>:"/\\\\|?*\\0')

    out: list[str] = []
    for ch in s:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            out.append("_")
            continue
        if code < 32 or code == 127:
            out.append("_")
            continue
        if ch in invalid:
            out.append("_")
            continue
        out.append(ch)

    s2 = "".join(out)
    s2 = re.sub(r"\\s+", " ", s2).strip()
    s2 = s2.rstrip(". ")  # avoid Windows trailing dot/space weirdness
    return s2


def _choose_index(max_value: int, prompt: str) -> int:
    return _choose_index_or_back(max_value=max_value, prompt=prompt, allow_back=False)


def _choose_index_or_back(*, max_value: int, prompt: str, allow_back: bool) -> int:
    while True:
        raw = typer.prompt(prompt).strip()
        if allow_back and (raw == "0" or raw.lower() in {"b", "back"}):
            raise BackRequested()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= max_value:
                return idx - 1
        console.print(f"[red]Please enter a number from 1 to {max_value}.[/red]")


def _select_media(media_files: list[Path], *, allow_back: bool) -> Path:
    console.print("\n[bold]Media files in input/[/bold]")
    if allow_back:
        console.print("[dim]Tip: enter 0 to go back[/dim]")
    for i, p in enumerate(media_files, start=1):
        kind = "video" if p.suffix.lower() in VIDEO_EXTS else "audio"
        console.print(f"  {i}. {p.name}  [dim]({kind})[/dim]")
    idx = _choose_index_or_back(max_value=len(media_files), prompt="Choose a file (number)", allow_back=allow_back)
    return media_files[idx]


def _prompt_output_stem_or_back(*, default_stem: str) -> str:
    console.print("\n[bold]Output file name[/bold]")
    console.print("[dim]Tip: type 'b' to go back[/dim]")
    try:
        safe_default = _safe_stem(default_stem)
    except ValueError:
        safe_default = "transcript"
    while True:
        new_stem_raw = typer.prompt("Edit name (without extension)", default=safe_default).strip()
        if new_stem_raw.lower() in {"b", "back"}:
            raise BackRequested()
        if not new_stem_raw:
            new_stem_raw = safe_default
        try:
            return _safe_stem(new_stem_raw)
        except ValueError as e:
            console.print(f"[red]Invalid name: {e}[/red]")
            use_default = typer.confirm(f"Use default name `{safe_default}`?", default=True)
            if use_default:
                return safe_default


def _prompt_model_choice(*, default_model: str, allow_back: bool) -> str:
    options = ["tiny", "base", "small", "medium", "large-v3", "Custom..."]
    default_idx = options.index(default_model) if default_model in options else 3  # medium

    console.print("\n[bold]Model selection[/bold]")
    if allow_back:
        console.print("[dim]Tip: enter 0 to go back[/dim]")
    for i, opt in enumerate(options, start=1):
        suffix = " [dim](default)[/dim]" if (i - 1) == default_idx else ""
        console.print(f"  {i}. {opt}{suffix}")

    idx = _choose_index_or_back(max_value=len(options), prompt="Choose a model (number)", allow_back=allow_back)
    selected = options[idx]
    if selected != "Custom...":
        return selected

    while True:
        raw = typer.prompt("Model name (e.g. small, medium, large-v3) [or 'b' to go back]").strip()
        if allow_back and raw.lower() in {"b", "back"}:
            raise BackRequested()
        if raw:
            return raw
        console.print("[red]Please enter a model name.[/red]")


def _prompt_language_choice(*, default_language: str, allow_back: bool) -> str | None:
    """
    Returns:
      - None for auto-detect
      - "en" for English
      - "vi" for Vietnamese
    """
    options: list[tuple[str, str | None]] = [
        ("Auto", None),
        ("English (en)", "en"),
        ("Vietnamese (vi)", "vi"),
    ]
    default_idx = 0
    if default_language.lower() in {"en", "english"}:
        default_idx = 1
    elif default_language.lower() in {"vi", "vietnamese"}:
        default_idx = 2

    console.print("\n[bold]Language selection[/bold]")
    if allow_back:
        console.print("[dim]Tip: enter 0 to go back[/dim]")
    for i, (label, _) in enumerate(options, start=1):
        suffix = " [dim](default)[/dim]" if (i - 1) == default_idx else ""
        console.print(f"  {i}. {label}{suffix}")
    idx = _choose_index_or_back(max_value=len(options), prompt="Choose a language (number)", allow_back=allow_back)
    return options[idx][1]


def _select_or_create_results_dir_or_back() -> tuple[Path, bool]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dirs = sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir()], key=lambda p: p.name.lower())

    console.print("\n[bold]Output folder (under results/)[/bold]")
    console.print("[dim]Tip: enter 0 to go back[/dim]")
    console.print("  1. Create new folder")
    if dirs:
        for i, d in enumerate(dirs, start=2):
            console.print(f"  {i}. Use existing: {d.name}/")
        idx = _choose_index_or_back(max_value=1 + len(dirs), prompt="Choose an option (number)", allow_back=True)
    else:
        idx = _choose_index_or_back(max_value=1, prompt="Choose an option (number)", allow_back=True)

    if idx == 0:
        while True:
            raw = typer.prompt("New folder name [or 'b' to go back]").strip()
            if raw.lower() in {"b", "back"}:
                raise BackRequested()
            sanitized = _sanitize_component(raw)
            if sanitized != raw:
                use = typer.confirm(f"Use sanitized folder name `{sanitized}`?", default=True)
                if not use:
                    continue
            try:
                name = _safe_stem(sanitized)
            except ValueError as e:
                console.print(f"[red]Invalid folder name: {e}[/red]")
                continue
            out_dir = RESULTS_DIR / name
            out_dir.mkdir(parents=True, exist_ok=True)
            return out_dir, True

    out_dir = dirs[idx - 1]
    return out_dir, False


def _select_or_create_results_dir() -> tuple[Path, bool]:
    """
    Non-back version used by non-interactive flows.
    """
    while True:
        try:
            return _select_or_create_results_dir_or_back()
        except BackRequested:
            console.print("[red]Back is not available here.[/red]")


def _configure_wsl_cuda_library_path() -> None:
    enabled = _truthy_env("USE_GPU")
    if enabled is False:
        return

    # On WSL2, CUDA loader often needs `/usr/lib/wsl/lib` to be in the search path.
    # Also include NVIDIA pip-provided libs if they exist.
    paths: list[str] = []
    wsl_lib = "/usr/lib/wsl/lib"
    if Path(wsl_lib).exists():
        # Put WSL shim first so libcuda resolves from there.
        paths.append(wsl_lib)

    # Best effort: prefer importing namespace packages, but also fall back to
    # known install locations under the current venv.
    try:
        import nvidia.cublas.lib  # type: ignore
        import nvidia.cudnn.lib  # type: ignore
        import nvidia.cuda_runtime.lib  # type: ignore

        paths.extend(
            [
                list(nvidia.cublas.lib.__path__)[0],
                list(nvidia.cudnn.lib.__path__)[0],
                list(nvidia.cuda_runtime.lib.__path__)[0],
            ]
        )
    except Exception:
        site_packages = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        for rel in ("nvidia/cublas/lib", "nvidia/cudnn/lib", "nvidia/cuda_runtime/lib"):
            candidate = site_packages / rel
            if candidate.exists():
                paths.append(str(candidate))

    if not paths:
        return

    existing = os.environ.get("LD_LIBRARY_PATH")
    merged = ":".join(paths + ([existing] if existing else []))
    os.environ["LD_LIBRARY_PATH"] = merged


def _maybe_reexec_for_wsl_cuda() -> None:
    """
    Ensure LD_LIBRARY_PATH is set *before* CUDA-dependent libraries are loaded.

    On Linux, the dynamic loader typically reads LD_LIBRARY_PATH at process start.
    Setting it inside Python may be too late for some dlopen/load paths.
    """
    if _truthy_env("USE_GPU") is False:
        return
    if os.environ.get("TRANSCRIPT_REEXEC") == "1":
        return

    # Only attempt this on WSL2-like environments where the WSL lib path exists.
    if not Path("/usr/lib/wsl/lib").exists():
        return

    before = os.environ.get("LD_LIBRARY_PATH", "")
    _configure_wsl_cuda_library_path()
    after = os.environ.get("LD_LIBRARY_PATH", "")
    if after and after != before:
        os.environ["TRANSCRIPT_REEXEC"] = "1"
        os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


def _resolve_runtime_config() -> RuntimeConfig:
    use_gpu = _truthy_env("USE_GPU")
    if use_gpu is False:
        return RuntimeConfig(device="cpu", compute_type="int8")

    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return RuntimeConfig(device="cuda", compute_type="float16")
    except Exception:
        pass

    return RuntimeConfig(device="cpu", compute_type="int8")


def _ffmpeg_exe() -> str:
    import imageio_ffmpeg  # type: ignore

    return imageio_ffmpeg.get_ffmpeg_exe()


def _extract_audio_to_wav(video_path: Path, wav_path: Path) -> None:
    import ffmpeg  # type: ignore

    cmd = _ffmpeg_exe()
    (
        ffmpeg.input(str(video_path))
        .output(
            str(wav_path),
            ac=1,
            ar=16000,
            acodec="pcm_s16le",
            format="wav",
        )
        .overwrite_output()
        .run(cmd=cmd, capture_stdout=True, capture_stderr=True)
    )


def _transcribe_wav(
    wav_path: Path,
    *,
    model: str,
    language: str | None,
    runtime: RuntimeConfig,
) -> tuple[list[object], object]:
    from faster_whisper import WhisperModel  # type: ignore

    whisper = WhisperModel(model, device=runtime.device, compute_type=runtime.compute_type)
    segments, info = whisper.transcribe(
        str(wav_path),
        language=language,
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        word_timestamps=False,
    )
    duration = float(getattr(info, "duration", 0.0) or 0.0)

    segment_list: list[object] = []
    if duration > 0:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            t = progress.add_task("Transcribing...", total=duration)
            for seg in segments:
                segment_list.append(seg)
                end = float(getattr(seg, "end", 0.0) or 0.0)
                progress.update(t, completed=min(end, duration))
    else:
        segment_list = list(segments)
    return segment_list, info


def _render_markdown(
    *,
    title: str,
    source_video: Path,
    model: str,
    language: str | None,
    runtime: RuntimeConfig,
    segments: Iterable[object],
    info: object,
) -> str:
    detected_language = getattr(info, "language", None)
    detected_prob = getattr(info, "language_probability", None)
    duration = getattr(info, "duration", None)
    duration_after_vad = getattr(info, "duration_after_vad", None)

    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append("## Metadata")
    lines.append(f"- Source: `{source_video.as_posix()}`")
    lines.append(f"- Model: `{model}`")
    lines.append(f"- Language: `{language or 'auto'}`")
    lines.append(f"- Device: `{runtime.device}`")
    lines.append(f"- Compute type: `{runtime.compute_type}`")
    if detected_language is not None and detected_prob is not None:
        lines.append(f"- Detected language: `{detected_language}` ({float(detected_prob):.2f})")
    if duration is not None:
        lines.append(f"- Duration: `{float(duration):.2f}s`")
    if duration_after_vad is not None:
        lines.append(f"- Duration after VAD: `{float(duration_after_vad):.2f}s`")
    lines.append("")
    lines.append("## Transcript")
    lines.append("")

    for seg in segments:
        start = getattr(seg, "start", 0.0)
        end = getattr(seg, "end", 0.0)
        text = (getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        lines.append(f"- `{_fmt_ts(float(start))} → {_fmt_ts(float(end))}` {text}")
    lines.append("")
    return "\n".join(lines)


def _menu() -> None:
    while True:
        console.print("\n[bold]Main menu[/bold]")
        console.print("  1. Fetch (YouTube → input/)")
        console.print("  2. Transcribe (input/ → results/ markdown)")
        console.print("  3. Exit")
        choice = _choose_index(3, "Choose an option (number)")

        if choice == 0:
            url = typer.prompt("YouTube URL").strip()
            try:
                fetch(url=url, audio=False, video=False)
            except typer.Exit as e:
                if getattr(e, "exit_code", 0) == 130:
                    raise
        elif choice == 1:
            try:
                run_flow(model=DEFAULT_MODEL, language=DEFAULT_LANGUAGE, prompt_model=True)
            except typer.Exit as e:
                if getattr(e, "exit_code", 0) == 130:
                    raise
        else:
            return


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """
    Interactive entrypoint shown when running `transcript` with no subcommand.
    """
    if ctx.invoked_subcommand is not None:
        return
    _maybe_reexec_for_wsl_cuda()
    _menu()


def run_flow(*, model: str, language: str, prompt_model: bool) -> None:
    """
    Interactive flow: pick video -> rename -> choose results folder -> export Markdown.
    """
    _ensure_dirs()

    media_files = _list_media_files()
    if not media_files:
        console.print(f"[yellow]No media files found in `{INPUT_DIR}/`.[/yellow]")
        supported = ", ".join(sorted(VIDEO_EXTS | AUDIO_EXTS))
        console.print(f"Supported extensions: {supported}")
        raise typer.Exit(code=1)

    stage = "media"
    video_path: Path | None = None
    chosen_model = model
    chosen_language: str | None = None if language == "auto" else language
    out_stem: str | None = None
    out_dir: Path | None = None
    created_new_dir = False

    while True:
        try:
            if stage == "media":
                video_path = _select_media(media_files, allow_back=True)
                stage = "model" if prompt_model else "rename"
                continue

            if stage == "model":
                chosen_model = _prompt_model_choice(default_model=chosen_model, allow_back=True)
                stage = "language"
                continue

            if stage == "language":
                chosen_language = _prompt_language_choice(
                    default_language=chosen_language or language, allow_back=True
                )
                stage = "rename"
                continue

            if stage == "rename":
                assert video_path is not None
                console.print(f"Selected: {video_path.name}")
                out_stem = _prompt_output_stem_or_back(default_stem=video_path.stem)
                stage = "folder"
                continue

            if stage == "folder":
                out_dir, created_new_dir = _select_or_create_results_dir_or_back()
                stage = "process"
                continue

            if stage == "process":
                assert video_path is not None
                assert out_stem is not None
                assert out_dir is not None

                out_md = out_dir / f"{out_stem}.md"
                if out_md.exists():
                    overwrite = typer.confirm(f"`{out_md}` exists. Overwrite?", default=False)
                    if not overwrite:
                        stage = "folder"
                        continue

                runtime = _resolve_runtime_config()
                if runtime.device != "cuda" and _truthy_env("USE_GPU") is not False:
                    console.print("[yellow]GPU not available; falling back to CPU.[/yellow]")
                    console.print("Tip: set `USE_GPU=false` to skip GPU checks.")

                tmp_md = out_md.with_suffix(".md.tmp")
                tmp_wav_fd = None
                tmp_wav_path: Path | None = None
                try:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("{task.description}"),
                        BarColumn(),
                        TimeElapsedColumn(),
                        console=console,
                    ) as progress:
                        task = progress.add_task("Extracting audio (16kHz mono WAV)...", total=None)
                        tmp_wav_fd, tmp_wav_name = tempfile.mkstemp(prefix="audio_", suffix=".wav")
                        os.close(tmp_wav_fd)
                        tmp_wav_fd = None
                        tmp_wav_path = Path(tmp_wav_name)
                        _extract_audio_to_wav(video_path, tmp_wav_path)
                        progress.update(task, description="Audio extracted.", completed=1, total=1)

                    segments, info = _transcribe_wav(
                        tmp_wav_path,
                        model=chosen_model,
                        language=chosen_language,
                        runtime=runtime,
                    )

                    with Progress(
                        SpinnerColumn(),
                        TextColumn("{task.description}"),
                        BarColumn(),
                        TimeElapsedColumn(),
                        console=console,
                    ) as progress:
                        t = progress.add_task("Exporting markdown...", total=1)
                        md = _render_markdown(
                            title=out_stem,
                            source_video=video_path,
                            model=chosen_model,
                            language=chosen_language,
                            runtime=runtime,
                            segments=segments,
                            info=info,
                        )
                        tmp_md.write_text(md, encoding="utf-8", errors="replace")
                        progress.update(t, completed=1)

                    tmp_md.replace(out_md)
                    console.print(f"\n[green]Done.[/green] Wrote `{out_md}`")
                    return

                except KeyboardInterrupt:
                    console.print("\n[red]Interrupted. Cleaning up.[/red]")
                    if tmp_md.exists():
                        tmp_md.unlink(missing_ok=True)
                    if out_md.exists():
                        out_md.unlink(missing_ok=True)
                    raise typer.Exit(code=130)
                finally:
                    if tmp_wav_fd is not None:
                        try:
                            os.close(tmp_wav_fd)
                        except OSError:
                            pass
                    if tmp_wav_path is not None:
                        try:
                            tmp_wav_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    if created_new_dir and out_dir.exists():
                        try:
                            if not any(out_dir.iterdir()):
                                shutil.rmtree(out_dir)
                        except OSError:
                            pass

            raise typer.Exit(code=1)

        except BackRequested:
            if stage == "media":
                return
            if stage == "model":
                stage = "media"
                continue
            if stage == "language":
                stage = "model"
                continue
            if stage == "rename":
                stage = "language" if prompt_model else "media"
                continue
            if stage == "folder":
                stage = "rename"
                continue
            stage = "media"
            continue


@app.command()
def run(
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="Whisper model name, e.g. small/medium/large-v3."),
    language: str = typer.Option(DEFAULT_LANGUAGE, "--language", help="Language: auto, en, vi."),
) -> None:
    """
    Interactive flow: pick media -> rename -> choose results folder -> export Markdown.
    """
    _maybe_reexec_for_wsl_cuda()
    language = language.strip().lower()
    if language not in {"auto", "en", "vi"}:
        console.print("[red]Invalid --language. Use: auto, en, vi[/red]")
        raise typer.Exit(code=2)
    run_flow(model=model, language=language, prompt_model=False)


@app.command()
def doctor() -> None:
    """
    Print environment checks (ffmpeg path, CUDA visibility).
    """
    _maybe_reexec_for_wsl_cuda()
    _ensure_dirs()
    console.print("[bold]Environment[/bold]")
    console.print(f"- Python: `{sys.executable}`")
    console.print(f"- input/: `{INPUT_DIR.resolve()}`")
    console.print(f"- results/: `{RESULTS_DIR.resolve()}`")
    console.print(f"- ffmpeg: `{_ffmpeg_exe()}`")
    console.print(f"- USE_GPU: `{os.getenv('USE_GPU')}`")
    ld = os.getenv("LD_LIBRARY_PATH")
    if ld:
        console.print(f"- LD_LIBRARY_PATH: `{ld}`")
    if yt_dlp is not None:
        version = getattr(yt_dlp, "__version__", None)
        if not version:
            try:
                import importlib

                mod = importlib.import_module("yt_dlp.version")
                version = getattr(mod, "__version__", None)
            except Exception:
                version = None
        console.print(f"- yt-dlp: `{version or 'unknown'}`")
    else:
        console.print("- yt-dlp: [red]not installed[/red]")

    _configure_wsl_cuda_library_path()
    cuda_count = 0
    cuda_err: str | None = None
    try:
        import ctranslate2  # type: ignore

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception as e:
        cuda_err = repr(e)

    console.print(f"- CUDA devices (ctranslate2): `{cuda_count}`")
    if cuda_err:
        console.print(f"- CUDA error: `{cuda_err}`")

    # Quick dlopen smoke check for common CUDA libs (WSL GPU debugging).
    if os.getenv("LD_LIBRARY_PATH"):
        try:
            import ctypes

            for lib in ["libcudnn_ops.so.9", "libcudnn.so.9", "libcublas.so.12", "libcudart.so.12", "libcuda.so.1"]:
                try:
                    ctypes.CDLL(lib)
                    console.print(f"- dlopen: `{lib}` ok")
                except OSError as e:
                    console.print(f"- dlopen: `{lib}` fail: `{e}`")
        except Exception:
            pass


@app.command()
def fetch(
    url: str = typer.Argument(..., help="YouTube video URL"),
    audio: bool = typer.Option(
        False, "--audio", help="Download audio only (lighter)."
    ),
    video: bool = typer.Option(
        False, "--video", help="Download video (with audio if possible)."
    ),
) -> None:
    """
    Download a YouTube URL into `input/` as either audio-only or video.
    """
    _ensure_dirs()
    if yt_dlp is None:
        console.print("[red]yt-dlp is not installed.[/red] Install it in the venv: `pip install yt-dlp`")
        raise typer.Exit(code=1)

    if "youtube.com" not in url and "youtu.be" not in url:
        proceed = typer.confirm("URL does not look like YouTube. Continue anyway?", default=False)
        if not proceed:
            raise typer.Exit(code=0)

    if audio and video:
        console.print("[red]Choose only one: --audio or --video.[/red]")
        raise typer.Exit(code=1)

    if not audio and not video:
        audio = typer.confirm("Download audio only? (Recommended)", default=True)

    console.print(f"\n[bold]Fetching[/bold] {url}")
    console.print(f"Mode: {'audio' if audio else 'video'}")

    ffmpeg_path = _ffmpeg_exe()
    outtmpl = str((INPUT_DIR / "%(title).200B [%(id)s].%(ext)s").as_posix())

    ydl_opts: dict = {
        "outtmpl": outtmpl,
        "noplaylist": True,
        "restrictfilenames": True,
        "windowsfilenames": False,
        "ffmpeg_location": ffmpeg_path,
        "quiet": True,
        "no_warnings": True,
    }

    if audio:
        ydl_opts.update(
            {
                "format": "bestaudio/best",
                "postprocessors": [
                    {"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}
                ],
            }
        )
    else:
        ydl_opts.update(
            {
                "format": "bestvideo+bestaudio/best",
                "merge_output_format": "mp4",
            }
        )

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Downloading...", total=None)

        def hook(d: dict) -> None:
            status = d.get("status")
            if status == "downloading":
                downloaded = int(d.get("downloaded_bytes") or 0)
                total = int(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
                if total > 0:
                    progress.update(task, total=total, completed=min(downloaded, total))
                else:
                    progress.update(task, total=None)
            elif status == "finished":
                progress.update(task, description="Download finished. Post-processing...", total=1, completed=1)

        ydl_opts["progress_hooks"] = [hook]

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except KeyboardInterrupt:
            console.print("\n[red]Interrupted.[/red]")
            raise typer.Exit(code=130)

    console.print(f"[green]Done.[/green] Saved to `{INPUT_DIR}/`")
