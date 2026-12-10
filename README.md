# NeuralCompress

this is an experimental project. not suitable for product use.
これは実験的プロジェクトです。そのままでの製品等での使用はお控えください。

**NeuralCompress** is a compression suite and benchmark toolkit powered by neural audio codecs and optional entropy coding (LZMA / XZ preset 0–9).

It provides both an extreme high-ratio audio archiver (`.nc` container) and a benchmark runner to compare compression ratios, bitrates, and reconstruction fidelity (MeanDiff / SNR) across models.

---

## Key Features

- **3 Neural Audio Codecs**
  - **SNAC** (Hubert Siuzdak, 2024): Multi-scale hierarchical RVQ (`24kHz` / `32kHz` / `44.1kHz`). Minimum rate: under 1 kbps.
  - **DAC** (Descript Audio Codec, 2023): `44.1kHz` / `24kHz` / `16kHz` full-band.
  - **EnCodec** (Meta, 2022): Versatile multi-bandwidth benchmark baseline (`1.5 ~ 24 kbps`).
- **`.nc` Solid Container (Format v5)**
  - Compress individual audio tracks or pack entire folders/albums into a single solid `.nc` archive.
  - Solid compression shares dictionary history across tracks, yielding even higher compression ratios.
  - Self-contained metadata: Decompresses automatically without needing to specify the original codec or sample rate.
  - Supports audio files (`WAV` / `FLAC` / `OGG` / `MP3`) and chart/text files (`BMS` / `BME` / `BML` / `PMS` / `BMSON` / `TXT`) in the same archive, preserving directory structure and handling 0-byte / 0-second audio files gracefully.
- **OGG Passthrough Policy**
  - Selectively bypass neural encoding for a configurable percentage of files (e.g., `"smallest"` or `"largest"` by file size, or `"none"` to disable) and store them directly as OGG Vorbis inside the `.nc` container.
  - Any supported input format (`WAV` / `FLAC` / `MP3` / `OGG`) selected for passthrough is decoded and re-encoded to OGG Vorbis in memory at the configured quality (`ogg_passthrough_quality`).
- **Encode-Time Noise Gate Filter**
  - Automatically detects long zero-level/silent intervals (below `noise_gate_threshold_db` for at least `noise_gate_min_duration_ms`) and skips encoding them, storing only active audio segments with boundary crossfades (`noise_gate_fade_ms`).
  - Shared by both neural codec encoding and OGG passthrough. Includes a decode-time maximum silence guard (`decode_max_silence_sec`, default `300.0`s) against malformed archives.
- **LZMA/XZ Container Compression**
  - By default, the entire `.nc` container is compressed with LZMA/XZ (preset `9`).
  - Use `--raw` / `--no-compress` to skip LZMA and store raw tokens only (faster, larger file).
- **Memory-Bounded Streaming (OOM Safe)**
  - Chunked streaming encoding (`chunk_sec`, default `20.0`s) and decoding (`chunk_frames`, default `1024`) keep RAM/VRAM footprint bounded even for hour-long files.
  - Overlap-Add crossfade (`overlap_frames`, default `32`) between chunks eliminates click noise at chunk boundaries.
- **Stereo Support**
  - Encodes multi-channel audio with independent left/right streams (dual-mono) to preserve spatial imaging and true bitrate accuracy.
- **License**
  - All supported models are licensed under the MIT License.

---

## Supported Codecs & Licenses

| Codec | Creator / Year | Sampling Rate | Typical Bitrate | License |
| :--- | :--- | :--- | :--- | :--- |
| **SNAC** | Hubert Siuzdak (2024) | 24 / 32 / 44.1 kHz | 0.98 ~ 2.6 kbps | MIT |
| **DAC** | Descript (2023) | 44.1 / 24 / 16 kHz | ~8.0 kbps (44kHz, 9 codebooks) | MIT |
| **EnCodec** | Meta (2022) | 24 kHz | 1.5 ~ 24 kbps | MIT |

---

## Installation

### 1. Requirements
- Python 3.10+ (tested on Python 3.11, 3.12, and 3.15)
- PyTorch & Torchaudio (GPU/CUDA recommended for fastest encoding; `ffmpeg` recommended for MP3 decoding via torchaudio)

```bash
# Core dependencies
pip install torch torchaudio soundfile transformers huggingface_hub

# Codec packages
pip install descript-audio-codec snac
```

> **Note on NumPy 2.x:**
> NeuralCompress includes an automatic compatibility patch for NumPy 2.x and legacy tensorboard dependencies inside DAC, so NumPy downgrading is not required.

---

## Quick Start & CLI Usage

`neural_compress.py` provides all tools (`encode`, `decode`, `bench`).

### 1. Encode Audio to `.nc` Compressed File

#### Compress a single file:
```bash
# Compress using SNAC (uses constants.py default: 44kHz) with LZMA preset 9 (default)
python3 neural_compress.py encode input.wav -o music.nc --codec snac

# Skip LZMA for faster output (larger file)
python3 neural_compress.py encode input.wav -o music.nc --codec snac --raw
```

#### Archive an entire album/song folder (audio + charts) into a single `.nc` file:
```bash
# Solid archive: Packs audio (WAV/FLAC/OGG/MP3) via neural codec / OGG passthrough + charts (BMS/BME/BML/PMS/BMSON/TXT) as raw binary into one archive
python3 neural_compress.py encode ./bms_folder/ -o ./compressed_files/ --codec snac
```

#### Batch compress a folder into separate individual `.nc` files:
```bash
python3 neural_compress.py encode ./wav_folder/ -o ./compressed/ --separate --codec dac
```

---

### 2. Decode `.nc` Back to Audio

Decompressing requires no codec flags. All configuration is stored inside the `.nc` header.
Multi-track audio (or folder archives) is decoded to **OGG** format by default; a single file can be decoded to WAV/OGG/FLAC by specifying the output extension.

#### Decompress a single file:
```bash
python3 neural_compress.py decode music.nc -o restored.ogg
```

#### Decompress an entire multi-track archive:
```bash
# Restores all audio and text files into the output folder with original filenames and directory structure
python3 neural_compress.py decode my_album.nc -o ./restored_album/
```

---

### 3. Run Compression Benchmark Across Models

Benchmark all configured codecs on a file or folder of audio files:

```bash
# Run benchmark using settings from constants.py (LZMA preset 9 by default)
python3 neural_compress.py bench test_audio/

# Run benchmark with specific codecs and custom CSV output path
python3 neural_compress.py bench test_audio/ --codecs snac,dac --output_csv results.csv
```

When multiple audio files or text files are present, `bench` also prints a **Folder Solid Archive Summary** comparing solid `.nc` archive size against the sum of separate `.nc` files, along with average `MeanDiff` and `SNR`.

#### Output Artifacts:
- `compression_summary.csv`: Table containing storage type (`neural` / `ogg_passthrough`), file sizes, token counts, theoretical/practical bitrates (kbps), compression ratio (%), size reduction (%), `mean_abs_diff`, `snr_db`, and encode time.
- `compressed_files/`: Generated `.nc` container files (fully decodable standalone and folder solid archives).
- `reconstructed_audio/`: Decoded OGG files for listening and blind A/B testing.

---

### 4. CLI Options Reference

| Option | Applies to | Description |
| :--- | :--- | :--- |
| `--codec` | encode, bench | Codec name (for `bench`, accepts comma-separated list as alias of `--codecs`): `snac`, `dac`, `encodec` |
| `--codecs` | bench | Comma-separated codec list (e.g. `snac,dac`) |
| `--output_csv` | bench | Output summary CSV path (overrides `constants.py`) |
| `--separate` | encode | Save each file as individual `.nc` instead of solid archive |
| `--archive` | encode | Force solid archive mode |
| `--mono` | encode, bench | Force mixdown to mono |
| `--raw` / `--no-compress` | encode, bench | Store payload without LZMA compression (disables default LZMA compression) |
| `--lzma-preset N` | encode, bench | Set LZMA compression preset N (`0`–`9`, default from `constants.py`) |
| `--snac_model` | encode, bench | SNAC model: `24khz`, `32khz`, `44khz` |
| `--dac_nq N` | encode, bench | DAC quantizers (`1`–`9`) |
| `--encodec_bw` | encode, bench | EnCodec bandwidth: `1.5` / `3.0` / `6.0` / `12.0` / `24.0` kbps |

---

## Configuration (`constants.py`)

Key settings in `constants.py` (some overridable via CLI):

```python
chunk_sec      = 20.0        # Streaming chunk length in seconds
chunk_frames   = 1024        # Decode chunk size in frames
overlap_frames = 32          # OLA crossfade overlap frames

input_dir         = "test_audio"
output_csv        = "compression_summary.csv"
compressed_dir    = "compressed_files"
reconstructed_dir = "reconstructed_audio"

reconstruct    = True        # Save reconstructed audio (OGG) during benchmark
save_nc        = True        # Save .nc files during benchmark
force_mono     = False       # Stereo passthrough by default

enabled_codecs = ["encodec", "dac", "snac"]

compress_nc    = True        # Default: LZMA/XZ compression enabled
lzma_preset    = 9           # LZMA preset (0–9; 9 = maximum compression)

codec_params = {
    "encodec": {"bandwidth": 24.0, "model_name": "facebook/encodec_24khz"},
    "dac":     {"n_quantizers": 9, "model_type": "44khz"},
    "snac":    {"model_type": "44khz"},
}

# Encode-time filter (Noise Gate; shared by neural encoding & OGG passthrough)
enable_noise_gate          = True
noise_gate_threshold_db    = -70.0   # Silence threshold (dBFS)
noise_gate_min_duration_ms = 500.0   # Minimum consecutive silence duration (ms)
noise_gate_fade_ms         = 5.0     # Boundary fade duration to prevent clicks (ms)
decode_max_silence_sec     = 300.0   # Max allowed silence interval at decode (sec)

# OGG Passthrough policy
ogg_passthrough_mode    = "smallest" # "largest" | "smallest" | "none"
ogg_passthrough_percent = 30.0       # Percentage of files to passthrough (0.0–100.0%)
ogg_passthrough_quality = 0.7        # OGG Vorbis quality (0.0–1.0)
```

---

## Compressed-Folder FUSE Mount (`ncmount`)

`ncmount.py` mounts a directory containing `.nc` archives as a **read-only FUSE filesystem** ("compressed folder"), exposing each `song.nc` as a virtual directory `song/` while passing through normal files and directories untouched.

### Features
- **Fast `ls` / `stat` without `torch`**: `ncmount_vfs.py` parses `.nc` metadata and `text_files` using only Python stdlib (`lzma`, `struct`, `json`), with on-the-fly 44-byte RIFF/WAVE header synthesis for audio probes.
- **Unified `.wav` view**: All audio entries inside `.nc` (both `neural` and `ogg_passthrough`) are exposed as 16-bit PCM `.wav` files and decoded on demand.
- **Singleflight & LRU cache**: Concurrent reads of the same track share a single decode, and decoded WAVs are cached in memory (LRU).
- **VRAM / OOM protection**: Uses `torch.inference_mode()`, immediate `.detach().cpu()`, periodic `torch.cuda.empty_cache()`, automatic CPU fallback on CUDA OOM, and an idle-timeout reaper that unloads codec models.

### Installation & Usage

`ncmount` uses `fusepy` (which requires system `libfuse.so.2` and `fusermount`):

```bash
pip install fusepy
```

Mount and unmount:

```bash
mkdir -p ./mounttmp
python3 ncmount.py ./source_dir ./mounttmp
# Foreground mode:
# python3 ncmount.py -f ./source_dir ./mounttmp

# Unmount:
fusermount -u ./mounttmp   # or: umount ./mounttmp
```

Options:
- `--device {auto,cpu,cuda}`: Decode device (default: `auto`)
- `--cache-mb N`: In-memory LRU WAV cache limit in MiB (default: `512`)
- `--vfs-cache-size N`: Max cached `.nc` index entries (default: `32`)
- `--idle-unload-sec S`: Unload neural codec models & VRAM after `S` idle seconds (`0` disables; default: `60`)
- `--allow-other` / `-f, --foreground` / `-v, --verbose`

---

## Project Structure

```text
compress/
├── neural_compress.py     # Main unified CLI (encode, decode, bench)
├── cli.py                 # CLI argument parsing and subcommand dispatch
├── config.py              # AppConfig dataclass; loads constants.py + CLI overrides
├── constants.py           # Central configuration (chunk size, codecs, filters, passthrough, LZMA)
├── benchmark.py           # Benchmark runner (called via neural_compress.py bench)
├── audio_decoder.py       # Multi-format audio loader/saver (WAV/FLAC/OGG/MP3) & text collector
├── container.py           # .nc v5 container pack / unpack (solid archive, OGG passthrough, XZ auto-detect)
├── metrics.py             # Token count, bitrate/ratio, and reconstruction fidelity (MAE/SNR) metrics
├── encode_filters.py      # Encode-time filter pipeline (NoiseGateFilter & decode silence guard)
├── ogg_passthrough.py     # OGG Vorbis passthrough selection and encoding/decoding
├── ncmount.py             # Read-only FUSE filesystem ("compressed folder") CLI & Operations
├── ncmount_vfs.py         # Pure-stdlib .nc VFS index, virtual router, and WAV header synthesis
├── ncmount_audio.py       # On-demand WAV decoder, Singleflight, LRU cache, and VRAM lifecycle
├── neural_codecs/         # Codec implementations
│   ├── __init__.py        # Dynamic codec factory and registry
│   ├── base.py            # BaseCodecCompressor (chunked streaming, OLA crossfade, stereo dual-mono)
│   ├── snac.py            # SNAC wrapper (multi-scale RVQ interleaving)
│   ├── dac.py             # DAC wrapper (44kHz / 24kHz / 16kHz)
│   └── encodec.py         # EnCodec wrapper
├── compressed_files/      # Output compressed .nc packages
└── reconstructed_audio/   # Output reconstructed audio (OGG)
```

---

## License

This repository is licensed under the MIT License. Please refer to individual model source repositories for pretrained model weights licenses (see table above).
