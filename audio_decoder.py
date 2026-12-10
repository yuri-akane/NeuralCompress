"""
audio_decoder.py - Multi-format audio file loader for NeuralCompress.

Supports WAV, FLAC, OGG (Vorbis), and MP3 formats.
Decodes any supported format to a float32 PCM waveform tensor.

Backend priority:
  1. soundfile  - fast and stable for WAV / FLAC / OGG
  2. torchaudio - fallback for MP3 and other formats (requires ffmpeg or sox)
"""

from pathlib import Path

import torch


# Supported audio file extensions (lowercase and uppercase)
SUPPORTED_EXTENSIONS: set[str] = {
    ".wav", ".WAV",
    ".flac", ".FLAC",
    ".ogg", ".OGG",
    ".mp3", ".MP3",
}

# Supported text file extensions (e.g. BMS, BME, BML, PMS, BMSON chart files)
SUPPORTED_TEXT_EXTENSIONS: set[str] = {
    ".bms", ".BMS",
    ".bme", ".BME",
    ".bml", ".BML",
    ".pms", ".PMS",
    ".bmson", ".BMSON",
    ".txt", ".TXT",
}


def get_supported_extensions() -> set[str]:
    """Return the set of supported audio file extensions."""
    return SUPPORTED_EXTENSIONS


def get_supported_text_extensions() -> set[str]:
    """Return the set of supported text file extensions."""
    return SUPPORTED_TEXT_EXTENSIONS


def load_audio_file(path: Path) -> tuple[torch.Tensor, int]:
    """
    Load any supported audio file and return a float32 PCM waveform tensor.

    Attempts to decode using soundfile first (fast, WAV/FLAC/OGG).
    Falls back to torchaudio for formats soundfile cannot handle (e.g. MP3).

    Args:
        path: Path to the audio file (.wav / .flac / .ogg / .mp3)

    Returns:
        waveform: torch.Tensor of shape [channels, samples], dtype=float32
        sample_rate: int

    Raises:
        RuntimeError: If the file cannot be decoded by any available backend.
        ValueError:   If the file extension is not in SUPPORTED_EXTENSIONS.
    """
    path = Path(path)

    if path.suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format: '{path.suffix}'. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Handle 0-byte empty files as 0-second mono audio
    if path.is_file() and path.stat().st_size == 0:
        return torch.zeros((1, 0), dtype=torch.float32), 44100

    # --- Backend 1: soundfile ------------------------------------------------
    try:
        import soundfile as sf
        audio_data, sample_rate = sf.read(str(path), dtype="float32")
        # soundfile returns [samples] (mono) or [samples, channels] (multi)
        waveform = torch.from_numpy(audio_data)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)   # [1, samples]
        else:
            waveform = waveform.t().contiguous()  # [channels, samples]
        return waveform, int(sample_rate)
    except Exception as sf_err:
        # soundfile may not support MP3; try torchaudio next
        pass

    # --- Backend 2: torchaudio -----------------------------------------------
    try:
        import torchaudio
        # torchaudio.load returns ([channels, samples], sample_rate) already
        waveform, sample_rate = torchaudio.load(str(path))
        waveform = waveform.to(torch.float32)
        return waveform, int(sample_rate)
    except Exception as ta_err:
        # Fallback for header-only / malformed 0-second WAV (e.g. 44-byte RIFF/WAVE without valid data chunk)
        try:
            file_size = path.stat().st_size
            if path.suffix.lower() == ".wav" and file_size <= 44:
                header = path.read_bytes()
                if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
                    import struct
                    channels, sample_rate = 1, 44100
                    if len(header) >= 28 and header[12:16] == b"fmt ":
                        channels = max(1, struct.unpack("<H", header[22:24])[0])
                        sr_val = struct.unpack("<I", header[24:28])[0]
                        if sr_val > 0:
                            sample_rate = sr_val
                    return torch.zeros((channels, 0), dtype=torch.float32), sample_rate
        except Exception:
            pass

        raise RuntimeError(
            f"Failed to decode '{path.name}'.\n"
            f"  soundfile error : {sf_err}\n"
            f"  torchaudio error: {ta_err}\n"
            f"For MP3 support, ensure ffmpeg is installed (e.g. `sudo apt install ffmpeg`)."
        ) from ta_err


def collect_audio_files(directory: Path, recursive: bool = True) -> list[Path]:
    """
    Collect all supported audio files from a directory.

    Args:
        directory: Path to the directory to scan.
        recursive: If True (default), descend into subdirectories recursively.

    Returns:
        Sorted list of Path objects for supported audio files.
    """
    if recursive:
        files = [
            f for f in directory.rglob("*")
            if f.is_file() and f.suffix in SUPPORTED_EXTENSIONS
        ]
    else:
        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix in SUPPORTED_EXTENSIONS
        ]
    return sorted(files)


def collect_text_files(directory: Path, recursive: bool = True) -> list[Path]:
    """
    Collect all supported text files (BMS/BME/BML/PMS/BMSON) from a directory.

    Args:
        directory: Path to the directory to scan.
        recursive: If True (default), descend into subdirectories recursively.

    Returns:
        Sorted list of Path objects for supported text files.
    """
    valid_exts = {ext.lower() for ext in SUPPORTED_TEXT_EXTENSIONS}
    if recursive:
        files = [
            f for f in directory.rglob("*")
            if f.is_file() and f.suffix.lower() in valid_exts
        ]
    else:
        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in valid_exts
        ]
    return sorted(files)


def save_audio_file(path: Path | str, waveform: torch.Tensor, sample_rate: int) -> None:
    """
    Save a float32 PCM waveform tensor [channels, samples] to an audio file.
    For .ogg files, streams in 10s blocks with Vorbis compression_level=0.3
    to prevent libsndfile buffer overflow / segfault on long audio.
    """
    import soundfile as sf

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure C-contiguous memory layout
    audio_data = (
        waveform.squeeze(0).cpu().numpy()
        if waveform.shape[0] == 1
        else waveform.t().contiguous().cpu().numpy()
    )
    channels = waveform.shape[0]

    if out_path.suffix.lower() == ".ogg":
        import constants
        compression_level = float(max(0.0, min(1.0, 1.0 - constants.ogg_passthrough_quality)))
        # Stream in blocks (10s) to prevent libsndfile buffer overflow / Segfault on long audio
        chunk_samples = sample_rate * 10
        with sf.SoundFile(
            str(out_path),
            mode="w",
            samplerate=sample_rate,
            channels=channels,
            format="OGG",
            compression_level=compression_level,
        ) as f:
            for start_idx in range(0, len(audio_data), chunk_samples):
                f.write(audio_data[start_idx : start_idx + chunk_samples])
    else:
        sf.write(str(out_path), audio_data, sample_rate)

