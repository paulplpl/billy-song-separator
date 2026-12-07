import sys
import shutil
import zipfile
import subprocess
from pathlib import Path
from uuid import uuid4

import numpy as np

import gradio as gr
import torch
import librosa


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "separated"
PACKAGE_DIR = BASE_DIR / "packages"
ZIP_DIR = BASE_DIR / "zips"
SAMPLE_RATE = 24000
DOWNMIX_MODES = ("Average", "Left channel", "Right channel", "Side channel", "Original stereo")
STEMS = ("vocals", "drums", "bass", "other")

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
PACKAGE_DIR.mkdir(exist_ok=True)
ZIP_DIR.mkdir(exist_ok=True)


def run_cmd(cmd):
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(str(x) for x in cmd)
            + "\n\nSTDOUT:\n"
            + result.stdout
            + "\n\nSTDERR:\n"
            + result.stderr
        )
    return result


def check_cuda():
    if not torch.cuda.is_available():
        return "CUDA not available"

    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    return f"CUDA available: {name}, capability {capability}"


def safe_name(path: str) -> str:
    stem = Path(path).stem
    keep = []
    for ch in stem:
        if ch.isalnum() or ch in "._- ":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip()


def audio_channels(input_path: Path):
    result = run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=channels", "-of", "csv=p=0",
        str(input_path),
    ])
    return int(result.stdout.strip())


def downmix_filter(mode, channels):
    if mode not in DOWNMIX_MODES:
        raise ValueError(f"Unknown downmix mode: {mode}")
    # Mono has no right or side channel; duplicate it unchanged in every mode.
    if channels == 1:
        return "pan=stereo|c0=c0|c1=c0"
    if channels != 2:
        raise ValueError("Downmix requires mono or stereo input; convert multichannel audio first.")
    return {
        "Average": "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1",
        "Left channel": "pan=stereo|c0=c0|c1=c0",
        "Right channel": "pan=stereo|c0=c1|c1=c1",
        "Side channel": "pan=stereo|c0=0.5*c0-0.5*c1|c1=0.5*c0-0.5*c1",
        "Original stereo": "anull",
    }[mode]


def convert_to_wav(input_path: Path, output_path: Path, downmix_mode="Average"):
    audio_filter = downmix_filter(downmix_mode, audio_channels(input_path))
    run_cmd([
        "ffmpeg", "-y", "-i", str(input_path),
        "-map", "0:a:0", "-vn", "-map_metadata", "-1",
        "-af", audio_filter, "-ac", "2", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", str(output_path),
    ])


def mix_stems(input_files, output_path: Path, downmix_mode="Average"):
    # Mix native float stems, then apply the same channel policy as individual stems.
    # Normalize by averaging; no lookahead limiter or unsupported latency option.
    cmd = ["ffmpeg", "-y"]
    filters = []
    labels = []
    for i, file in enumerate(input_files):
        cmd.extend(["-i", str(file)])
        label = f"[s{i}]"
        filters.append(f"[{i}:a:0]{downmix_filter(downmix_mode, audio_channels(file))}{label}")
        labels.append(label)
    filters.append(
        "".join(labels) + f"amix=inputs={len(input_files)}:duration=longest:normalize=1[out]"
    )
    cmd.extend([
        "-filter_complex", ";".join(filters), "-map", "[out]",
        "-map_metadata", "-1", "-ac", "2", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", str(output_path),
    ])
    run_cmd(cmd)


def detect_bpm(audio_path: Path):
    y, sr = librosa.load(str(audio_path), mono=True, sr=SAMPLE_RATE)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.asarray(tempo).reshape(-1)[0]), len(beats)


def zip_folder(folder: Path, zip_path: Path):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in folder.rglob("*"):
            if file.is_file():
                z.write(file, file.relative_to(folder))


def separate_audio(file, model_name, segment, overlap, downmix_mode, estimate_bpm):
    if file is None:
        return "No file uploaded.", None, None

    if not torch.cuda.is_available():
        return check_cuda(), None, None

    # Separate job directories prevent collisions between identical filenames.
    input_path = Path(str(file)) if isinstance(file, (str, Path)) else Path(file.name)
    clean_stem = safe_name(input_path.name) or "song"
    job_id = uuid4().hex[:12]
    upload_dir = UPLOAD_DIR / job_id
    output_dir = OUTPUT_DIR / job_id
    package_dir = PACKAGE_DIR / job_id / clean_stem
    zip_path = ZIP_DIR / job_id / f"{clean_stem}_{model_name}_wav_package.zip"

    try:
        for directory in (upload_dir, output_dir, package_dir, zip_path.parent):
            directory.mkdir(parents=True, exist_ok=True)
        uploaded_path = upload_dir / f"{clean_stem}{input_path.suffix}"
        shutil.copy2(input_path, uploaded_path)

        original_wav = package_dir / "full.wav"
        convert_to_wav(uploaded_path, original_wav, downmix_mode)

        # Preserve the original input for stereo Demucs inference.
        # Use native float WAV intermediates rather than lossy MP3 stems.
        demucs_cmd = [
            sys.executable, "-m", "demucs", "-n", model_name,
            "-d", "cuda", "--segment", str(int(segment)),
            "--overlap", str(overlap), "--float32",
            "--out", str(output_dir), str(uploaded_path),
        ]
        run_cmd(demucs_cmd)

        song_dir = output_dir / model_name / clean_stem
        native_stems = {stem: song_dir / f"{stem}.wav" for stem in STEMS}
        missing = [str(path) for path in native_stems.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing Demucs stems: " + ", ".join(missing))

        wav_stems = {}
        for stem, source in native_stems.items():
            target = package_dir / f"{stem}.wav"
            convert_to_wav(source, target, downmix_mode)
            wav_stems[stem] = target

        mix_stems([native_stems[k] for k in ("drums", "bass", "other")],
                  package_dir / "instrumental.wav", downmix_mode)
        mix_stems([native_stems[k] for k in ("drums", "bass")],
                  package_dir / "drums_bass.wav", downmix_mode)

        bpm_text = ""
        if estimate_bpm:
            try:
                bpm, beat_count = detect_bpm(wav_stems["drums"])
                bpm_text = f"\nEstimated BPM: {bpm:.2f} (drums; {beat_count} beats detected)"
            except Exception as e:
                bpm_text = f"\nBPM detection failed: {e}"

        zip_folder(package_dir, zip_path)
        files = sorted(str(p) for p in package_dir.glob("*.wav"))
        status = (
            f"Done.\n{check_cuda()}\nModel: {model_name}\n"
            f"Output: 2 channels, {SAMPLE_RATE} Hz, 16-bit PCM WAV\n"
            f"Downmix: {downmix_mode}\n"
            f"Package folder: {package_dir}\nFiles: {len(files)}{bpm_text}"
        )
        return status, str(zip_path), files
    except Exception as e:
        return f"Processing failed:\n\n{e}", None, None
    finally:
        # Keep final downloads, remove large temporary inference files.
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)


with gr.Blocks(title="CUDA Demucs WAV Separator") as demo:
    gr.Markdown("# CUDA Demucs WAV Separator")
    gr.Markdown(
        "Upload a song, split stems with Demucs on CUDA, export Billy-compatible 24,000 Hz 16-bit two-channel PCM WAV, "
        "and download a ZIP package."
    )

    file_input = gr.File(
        label="Upload MP3/WAV/FLAC/M4A",
        file_types=[".mp3", ".wav", ".flac", ".m4a"],
        type="filepath",
    )

    with gr.Row():
        model = gr.Dropdown(
            label="Model",
            choices=["htdemucs", "htdemucs_ft", "mdx_extra_q"],
            value="htdemucs",
        )
        segment = gr.Slider(
            label="Segment length",
            minimum=3,
            maximum=7,
            step=1,
            value=7,
        )
        overlap = gr.Slider(
            label="Overlap",
            minimum=0.0,
            maximum=0.5,
            step=0.05,
            value=0.25,
        )

    with gr.Row():
        downmix_mode = gr.Dropdown(
            label="Output downmix mode",
            choices=list(DOWNMIX_MODES),
            value="Average",
            info="Use Left or Right for phase cancellation; Side is experimental. Original stereo may cancel inside Billy. Mono inputs are duplicated unchanged.",
        )
        estimate_bpm = gr.Checkbox(
            label="Estimate BPM",
            value=True,
        )

    run_button = gr.Button("Separate and package WAV files")

    status = gr.Textbox(label="Status", lines=12)
    zip_output = gr.File(label="Download ZIP")
    file_list = gr.File(label="Generated WAV files", file_count="multiple")

    run_button.click(
        fn=separate_audio,
        inputs=[
            file_input,
            model,
            segment,
            overlap,
            downmix_mode,
            estimate_bpm,
        ],
        outputs=[status, zip_output, file_list],
    )


if __name__ == "__main__":
    print(check_cuda())
    demo.launch(server_name="0.0.0.0", server_port=7860)
