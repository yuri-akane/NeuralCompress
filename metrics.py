"""
Compression and bitrate metrics calculation module for NeuralCompress (.nc).
Provides theoretical bounds and practical container (.nc) compression metrics.
"""

import math
from typing import Any


def calculate_compression_metrics(
    codes: Any,
    bits_per_token: int,
    original_size_bytes: int,
    duration_sec: float,
    compressed_size_bytes: int,
) -> dict[str, Any]:
    """
    Computes theoretical metrics and practical .nc container compression metrics.

    Args:
        codes: Tensor or array of discrete token indices
        bits_per_token: Codebook index representation bits (e.g., 10 for Encodec/DAC, 12 for SNAC)
        original_size_bytes: Size of original uncompressed input file in bytes
        duration_sec: Audio duration in seconds
        compressed_size_bytes: Size of the actual compressed .nc container in bytes

    Returns:
        metrics dict containing tokens, theoretical_bytes, theoretical_kbps, packed_bytes, packed_kbps, ratio_pct, savings_pct
    """
    total_tokens = codes.numel() if hasattr(codes, "numel") else len(codes)

    # Theoretical size based purely on bits/token (information entropy lower bound without container overhead)
    theoretical_bits = total_tokens * bits_per_token
    theoretical_bytes = int((theoretical_bits + 7) // 8)
    theo_bitrate_kbps = (theoretical_bytes * 8) / (duration_sec * 1000) if duration_sec > 0 else 0.0

    # Practical storage size (.nc container with LZMA compression)
    packed_bytes = compressed_size_bytes
    bitrate_kbps = (packed_bytes * 8) / (duration_sec * 1000) if duration_sec > 0 else 0.0

    # Compression ratio: (Compressed / Original) * 100%
    ratio_pct = (packed_bytes / original_size_bytes * 100) if original_size_bytes > 0 else 0.0
    savings_pct = 100.0 - ratio_pct

    return {
        "tokens": total_tokens,
        "theoretical_bytes": theoretical_bytes,
        "theoretical_kbps": round(theo_bitrate_kbps, 2),
        "packed_bytes": packed_bytes,
        "packed_kbps": round(bitrate_kbps, 2),
        "ratio_pct": round(ratio_pct, 2),
        "savings_pct": round(savings_pct, 2),
    }


def calculate_reconstruction_metrics(
    ref_wav: Any,
    rec_wav: Any,
) -> dict[str, float | None]:
    """
    Computes waveform reconstruction fidelity metrics between reference and decoded audio.

    Args:
        ref_wav: Reference waveform tensor of shape [channels, samples] (at target sample rate)
        rec_wav: Reconstructed waveform tensor of shape [channels, samples]

    Returns:
        metrics dict containing:
            - mean_abs_diff: Mean absolute sample difference (MAE), or None if empty
            - snr_db: Signal-to-Noise Ratio in dB, or None if empty/silent
    """
    min_len = min(ref_wav.shape[-1], rec_wav.shape[-1])
    if min_len == 0:
        return {"mean_abs_diff": None, "snr_db": None}

    min_ch = min(ref_wav.shape[0], rec_wav.shape[0])
    if min_ch == 0:
        return {"mean_abs_diff": None, "snr_db": None}

    ref = ref_wav[:min_ch, :min_len].detach().cpu().float()
    rec = rec_wav[:min_ch, :min_len].detach().cpu().float()
    diff = ref - rec

    mean_abs_diff = round(diff.abs().mean().item(), 6)

    signal_power = (ref ** 2).mean().item()
    if signal_power <= 0.0:
        snr_db = None
    else:
        noise_power = (diff ** 2).mean().item()
        snr_db = round(10.0 * math.log10(signal_power / max(noise_power, 1e-12)), 2)

    return {
        "mean_abs_diff": mean_abs_diff,
        "snr_db": snr_db,
    }
