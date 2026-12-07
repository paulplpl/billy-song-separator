# Billy Song Separator

A local Gradio web interface for GPU-accelerated music source separation with Demucs, producing WAV files suitable for [Billy B-Assistant](https://github.com/Thokoop/billy-b-assistant). No Docker required.

## Features

- Upload MP3, WAV, FLAC or M4A and download individual tracks or a ZIP.
- Demucs CLI with CUDA: `htdemucs`, `htdemucs_ft`, `mdx_extra_q`.
- Native float WAV intermediates; no additional MP3 encoding.
- Selectable stereo downmix, optional BPM estimation from drums, isolated job directories and temporary-file cleanup.

## Installation (Ubuntu/Linux, NVIDIA Quadro P4000)

Use Python 3.10, a functioning NVIDIA driver (`nvidia-smi`), and FFmpeg/FFprobe. The Pascal GPU (compute capability 6.1) requires a compatible PyTorch wheel; this setup uses CUDA 11.8 and PyTorch 2.1.2. The CUDA toolkit need not be installed separately for the wheel. Python 3.9 was used during earlier development; Python 3.10 is the recommended baseline for this package.

```bash
sudo apt update
sudo apt install ffmpeg python3.10-venv
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install numpy==1.26.4
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.1.2+cu118 torchaudio==2.1.2+cu118
python -m pip install -r requirements.txt -c constraints.txt
python -m pip check
```

Do not install TorchCodec into this older Torch environment. NumPy 2.x is incompatible with the selected Torch build.

Verify actual GPU execution (an `sm_60` binary can execute on `sm_61`):

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); print((torch.ones(4, device="cuda") * 2).cpu())'
```

## Run

```bash
source .venv/bin/activate
python main.py
```

Open http://localhost:7860 or http://YOUR_SERVER_IP:7860 on your LAN. The app listens on all interfaces without authentication; use only on a trusted network or restrict access with a firewall. First use of each model requires internet access to download weights. Start with `htdemucs`, segment 7 seconds, overlap 0.25; reduce segment length if VRAM is insufficient. `htdemucs_ft` is slower and may improve separation; `mdx_extra_q` is an older quantized alternative.

## Billy-compatible audio

Every exported file is **24,000 Hz, two channels, signed 16-bit PCM WAV**. Billy's song playback expects stereo samples and averages them internally; raw mono files can play too fast if copied directly into the song directory. Dual-mono output satisfies the stereo layout while allowing explicit control over phase cancellation. See [upstream issue #72](https://github.com/Thokoop/billy-b-assistant/issues/72) and the [integration branch](https://github.com/paulplpl/billy-b-assistant/tree/integration/upstream-v2.9.0).

| Mode | Output |
| --- | --- |
| Average | Identical channels, (L+R)/2; may cancel out-of-phase vocals |
| Left channel | Duplicate L, avoids interchannel cancellation |
| Right channel | Duplicate R, avoids interchannel cancellation |
| Side channel | Duplicate (L-R)/2, experimental |
| Original stereo | Preserve L and R; Billy may still cancel vocals |

Mono inputs are duplicated unchanged in every mode. Multichannel input beyond stereo must be converted first. Separation itself uses the uploaded original, not the downmixed export. Combined stems use normalized averaging (may be quieter) without a lookahead limiter, compatible with FFmpeg 4.4.2. BPM is an estimate and may be half/double the perceived beat.

ZIP contents:

| File | Purpose |
| --- | --- |
| `full.wav` | Complete song |
| `vocals.wav` | Mouth movement |
| `drums.wav` | Tail movement |
| `bass.wav` | Isolated bass |
| `other.wav` | Remaining instruments |
| `instrumental.wav` | Drums, bass and other |
| `drums_bass.wav` | Combined rhythm stem |

Use full, vocals and drums in Billy's song manager. Downloads are retained in `packages/` and `zips/`; remove old jobs manually when no longer needed. No personal audio or model weights are included in this repository.

## Status and credits

The application code is the working Billy export revision reported successful on the author's hardware. The dependency manifest is a proposed reproducible baseline, not a newly tested full environment lock. Uses [Demucs](https://github.com/facebookresearch/demucs), [PyTorch](https://pytorch.org/), [Gradio](https://www.gradio.app/), [FFmpeg](https://ffmpeg.org/) and [librosa](https://librosa.org/). The earlier [voice-separator-demucs](https://github.com/paladini/voice-separator-demucs) project inspired the workflow; this implementation invokes the Demucs CLI directly. No license for this application has been selected yet; upstream dependencies retain their own licenses.
