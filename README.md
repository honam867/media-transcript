# transcript-cli

CLI tool to:

- Fetch **YouTube** media (video or audio-only) into `input/`
- Run ASR (speech-to-text) and export a **Markdown transcript** into `results/`

> Goal: a simple, interactive, “classic CLI” question/answer workflow.

---

## Features

- **Main menu**: choose `Fetch` or `Transcribe` right after running `transcript`
- **Minimal fetch** (only 2 modes)
  - `--audio` (lighter/faster; recommended)
  - `--video` (video + audio)
- **Transcribe from `input/`**
  - Lists supported media files (video + audio)
  - Pick file → pick model → pick language → rename output → choose/create a folder under `results/`
  - Shows **progress** and supports **Back** navigation (`0`/`b`)
- **Default language**: `auto` (auto-detect), quick options: `en`, `vi`
- **GPU by default**, disable with `USE_GPU=false`

---

## Folder structure

```
./input/    # video/audio đầu vào (copy tay hoặc fetch)
./results/  # output markdown theo folder bạn chọn/tạo
```

---

## Requirements

- Python `>= 3.12`
- (Optional) NVIDIA GPU + WSL2 CUDA for faster GPU transcription
- No system `ffmpeg` required: the tool uses `imageio-ffmpeg` (bundled ffmpeg binary in the venv)

---

## Installation (no global install)

```bash
cd /home/nam/working/transcript

python3 -m venv .venv
. .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .
```

Environment checks:

```bash
. .venv/bin/activate
transcript doctor
```

---

## Usage

### 1) Use the interactive menu (recommended)

```bash
. .venv/bin/activate
transcript
```

The menu offers 2 pipelines:

- **Fetch**: download YouTube into `input/`
- **Transcribe**: pick a file from `input/` and export Markdown into `results/`

### 2) Fetch YouTube (minimal)

```bash
. .venv/bin/activate

# prompts audio vs video
transcript fetch "https://www.youtube.com/watch?v=..."

# force a mode
transcript fetch --audio "https://www.youtube.com/watch?v=..."
transcript fetch --video "https://www.youtube.com/watch?v=..."
```

### 3) Transcribe directly (skip the menu)

```bash
. .venv/bin/activate

# defaults: model=medium, language=auto
transcript run

# choose model
transcript run --model tiny
transcript run --model small
transcript run --model large-v3

# choose language (supported: auto|en|vi)
transcript run --language auto
transcript run --language en
transcript run --language vi
```

---

## GPU / CPU

- Default: the tool tries to run on **GPU**
- Disable GPU (use CPU):

```bash
USE_GPU=false transcript
```

Model suggestions by use-case:

- Clear English tutorials: `small` or `medium`
- Noisy/hard audio or lots of jargon: `medium` or `large-v3`
- Quick testing: `tiny`

---

## Markdown output

Output is written to:

`results/<folder>/<name>.md`

It includes:

- Metadata (source, model, language, device…)
- Transcript as bullet points with timestamps

---

## Troubleshooting

- **WSL2 cuDNN/CUDA issues**: run `transcript doctor` to inspect `LD_LIBRARY_PATH` and `dlopen` checks for CUDA libs.
- **Broken filename encoding**: the tool sanitizes names and asks you to confirm, to avoid creating files that can’t be opened.

---

## Roadmap (ideas)

- Resume/continue for long runs
- Additional exports: `.srt/.vtt/.json`
- Optional bilingual EN↔VI translation

---

## Contact

Contact: honam867@gmail.com
