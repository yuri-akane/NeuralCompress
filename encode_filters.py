"""
Encode-time audio filter module for NeuralCompress.
Provides extensible filter pipeline and NoiseGateFilter for zero-level compression.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any

import torch

try:
    import constants as _constants
    MAX_DECODE_SILENCE_SEC: float = float(getattr(_constants, "decode_max_silence_sec", 300.0))
except ImportError:
    MAX_DECODE_SILENCE_SEC = 300.0


@dataclass
class ActiveSegment:
    """Represents a non-zero audio segment to be encoded by a neural codec."""

    waveform: torch.Tensor  # [channels, samples]
    start_sec: float
    end_sec: float
    orig_samples: int
    fade_in: bool = False
    fade_out: bool = False


@dataclass
class FilterState:
    """State passed through the encode-time filter pipeline."""

    waveform: torch.Tensor  # [channels, samples]
    sample_rate: int
    zero_intervals: list[tuple[float, float]] = field(default_factory=list)
    active_segments: list[ActiveSegment] = field(default_factory=list)
    fade_ms: float = 0.0

    @property
    def has_segmentation(self) -> bool:
        """True if a filter (e.g. NoiseGateFilter) has segmented the audio."""
        return bool(self.zero_intervals) or bool(self.active_segments)


def detect_silence_mask(waveform: torch.Tensor, threshold_db: float) -> torch.Tensor:
    """
    Compute a 1D boolean mask [samples] where all channels are simultaneously
    at or below the given dBFS threshold.

    Replace or customize this function if RMS/windowed detection is needed later.
    """
    if waveform.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=waveform.device)

    linear_thresh = 10.0 ** (float(threshold_db) / 20.0)
    # All channels must be <= linear_thresh simultaneously
    max_abs_across_channels = waveform.abs().max(dim=0).values
    return max_abs_across_channels <= linear_thresh


def find_long_silence_runs(silence_mask: torch.Tensor, min_samples: int) -> list[tuple[int, int]]:
    """
    Find contiguous True runs in a 1D boolean mask with length >= min_samples.
    Returns a list of (start_idx, end_idx) half-open sample intervals.
    """
    total_samples = silence_mask.shape[0]
    if total_samples == 0 or min_samples <= 0 or total_samples < min_samples:
        return []

    mask_int = silence_mask.to(torch.int8)
    padded = torch.nn.functional.pad(mask_int, (1, 1), value=0)
    diffs = padded[1:] - padded[:-1]
    starts = (diffs == 1).nonzero(as_tuple=False).squeeze(-1)
    ends = (diffs == -1).nonzero(as_tuple=False).squeeze(-1)

    runs: list[tuple[int, int]] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if (e - s) >= min_samples:
            runs.append((s, e))
    return runs


def apply_boundary_fade(
    waveform: torch.Tensor,
    fade_samples: int,
    fade_in: bool = False,
    fade_out: bool = False,
) -> torch.Tensor:
    """
    Apply short linear fade-in and/or fade-out at segment boundaries to prevent
    click noise when transitioning to/from zero-level intervals.
    """
    total_samples = waveform.shape[-1]
    if total_samples == 0 or fade_samples <= 0 or (not fade_in and not fade_out):
        return waveform

    out = waveform.clone()
    max_fade = total_samples // 2 if (fade_in and fade_out) else total_samples
    n_fade = min(fade_samples, max_fade)
    if n_fade <= 0:
        return out

    if fade_in:
        ramp_in = torch.linspace(0.0, 1.0, n_fade, dtype=out.dtype, device=out.device)
        out[..., :n_fade] *= ramp_in
    if fade_out:
        ramp_out = torch.linspace(1.0, 0.0, n_fade, dtype=out.dtype, device=out.device)
        out[..., -n_fade:] *= ramp_out

    return out


class BaseEncodeFilter(abc.ABC):
    """Abstract base class for encode-time audio filters."""

    name: str = "base"

    @abc.abstractmethod
    def apply(self, state: FilterState) -> FilterState:
        """Transform FilterState and return the updated state."""
        pass


class NoiseGateFilter(BaseEncodeFilter):
    """
    Detects intervals where all channels remain <= threshold_db for at least
    min_duration_ms, marks them as zero-level intervals (start_sec, end_sec),
    and splits remaining audio into active segments with boundary fades.
    """

    name: str = "noise_gate"

    def __init__(
        self,
        threshold_db: float = -60.0,
        min_duration_ms: float = 500.0,
        fade_ms: float = 5.0,
    ):
        self.threshold_db = float(threshold_db)
        self.min_duration_ms = float(min_duration_ms)
        self.fade_ms = max(0.0, float(fade_ms))

    def apply(self, state: FilterState) -> FilterState:
        waveform = state.waveform
        sr = state.sample_rate
        total_samples = waveform.shape[-1]

        if total_samples == 0 or sr <= 0:
            return state

        min_samples = max(1, int(round(sr * self.min_duration_ms / 1000.0)))
        silence_mask = detect_silence_mask(waveform, self.threshold_db)
        zero_runs = find_long_silence_runs(silence_mask, min_samples)

        if not zero_runs:
            # No qualifying zero-level intervals; keep entire waveform as one active segment
            state.zero_intervals = []
            state.active_segments = [
                ActiveSegment(
                    waveform=waveform,
                    start_sec=0.0,
                    end_sec=total_samples / sr,
                    orig_samples=total_samples,
                    fade_in=False,
                    fade_out=False,
                )
            ]
            state.fade_ms = self.fade_ms
            return state

        fade_samples = int(round(sr * self.fade_ms / 1000.0)) if self.fade_ms > 0 else 0
        zero_intervals: list[tuple[float, float]] = []
        active_segments: list[ActiveSegment] = []

        cursor = 0
        for z_start, z_end in zero_runs:
            if z_start > cursor:
                fade_in = cursor > 0
                fade_out = True
                seg_wav = apply_boundary_fade(
                    waveform[:, cursor:z_start],
                    fade_samples=fade_samples,
                    fade_in=fade_in,
                    fade_out=fade_out,
                )
                active_segments.append(
                    ActiveSegment(
                        waveform=seg_wav,
                        start_sec=cursor / sr,
                        end_sec=z_start / sr,
                        orig_samples=z_start - cursor,
                        fade_in=fade_in,
                        fade_out=fade_out,
                    )
                )
            zero_intervals.append((z_start / sr, z_end / sr))
            cursor = z_end

        if cursor < total_samples:
            fade_in = cursor > 0
            fade_out = False
            seg_wav = apply_boundary_fade(
                waveform[:, cursor:total_samples],
                fade_samples=fade_samples,
                fade_in=fade_in,
                fade_out=fade_out,
            )
            active_segments.append(
                ActiveSegment(
                    waveform=seg_wav,
                    start_sec=cursor / sr,
                    end_sec=total_samples / sr,
                    orig_samples=total_samples - cursor,
                    fade_in=fade_in,
                    fade_out=fade_out,
                )
            )

        state.zero_intervals = zero_intervals
        state.active_segments = active_segments
        state.fade_ms = self.fade_ms
        return state


def build_encode_filters(config: Any) -> list[BaseEncodeFilter]:
    """Build ordered list of enabled encode-time filters from AppConfig."""
    filters: list[BaseEncodeFilter] = []
    filter_cfg = getattr(config, "filters", None)
    if filter_cfg is not None and getattr(filter_cfg, "enable_noise_gate", False):
        filters.append(
            NoiseGateFilter(
                threshold_db=filter_cfg.noise_gate_threshold_db,
                min_duration_ms=filter_cfg.noise_gate_min_duration_ms,
                fade_ms=filter_cfg.noise_gate_fade_ms,
            )
        )
    return filters


def apply_encode_filters(
    waveform: torch.Tensor,
    sample_rate: int,
    config: Any,
) -> FilterState:
    """Run all configured encode-time filters on the input waveform."""
    state = FilterState(waveform=waveform, sample_rate=sample_rate)
    for flt in build_encode_filters(config):
        state = flt.apply(state)
    return state


def encode_with_filters(
    compressor: Any,
    waveform: torch.Tensor,
    orig_sr: int,
    chunk_sec: float,
    mono: bool,
    config: Any,
) -> dict[str, Any]:
    """
    Apply encode-time filters and encode only active (non-zero) segments.

    Returns a dict ready for container metadata:
        - 'codes': torch.Tensor [channels, codebooks, total_frames]
        - 'channels': int
        - 'zero_intervals': list[[start_sec, end_sec], ...] (when gate applied)
        - 'active_segments': list[dict] (when gate applied)
        - 'fade_ms': float
    """
    # Mixdown to mono before filtering if requested so channel count & silence match
    work_wav = waveform.mean(dim=0, keepdim=True) if (mono and waveform.shape[0] > 1) else waveform
    state = apply_encode_filters(work_wav, orig_sr, config)

    # No segmentation filter active -> standard encode
    if not state.zero_intervals and not state.active_segments:
        codes = compressor.encode(work_wav, orig_sr, chunk_sec=chunk_sec, mono=False)
        return {
            "codes": codes,
            "channels": codes.shape[0],
        }

    # No zero-level intervals detected -> standard encode without extra segment overhead
    if not state.zero_intervals:
        codes = compressor.encode(work_wav, orig_sr, chunk_sec=chunk_sec, mono=False)
        return {
            "codes": codes,
            "channels": codes.shape[0],
        }

    num_channels = work_wav.shape[0]
    zero_intervals_meta = [[round(s, 6), round(e, 6)] for s, e in state.zero_intervals]

    # Entire file is zero-level -> 0 tokens stored
    if not state.active_segments:
        return {
            "codes": torch.empty((num_channels, 0, 0), dtype=torch.int16),
            "channels": num_channels,
            "zero_intervals": zero_intervals_meta,
            "active_segments": [],
            "fade_ms": state.fade_ms,
        }

    # Encode each active segment independently and concatenate along frame axis
    seg_codes_list: list[torch.Tensor] = []
    active_segments_meta: list[dict[str, Any]] = []
    frame_cursor = 0

    for seg in state.active_segments:
        seg_codes = compressor.encode(seg.waveform, orig_sr, chunk_sec=chunk_sec, mono=False)
        n_frames = seg_codes.shape[-1]
        seg_codes_list.append(seg_codes)
        active_segments_meta.append({
            "start_sec": seg.start_sec,
            "end_sec": seg.end_sec,
            "start_frame": frame_cursor,
            "end_frame": frame_cursor + n_frames,
            "orig_samples": seg.orig_samples,
            "fade_in": seg.fade_in,
            "fade_out": seg.fade_out,
        })
        frame_cursor += n_frames

    combined_codes = (
        torch.cat(seg_codes_list, dim=-1)
        if seg_codes_list
        else torch.empty((num_channels, 0, 0), dtype=torch.int16)
    )

    return {
        "codes": combined_codes,
        "channels": combined_codes.shape[0],
        "zero_intervals": zero_intervals_meta,
        "active_segments": active_segments_meta,
        "fade_ms": state.fade_ms,
    }


def validate_decode_silence_duration(
    original_samples: int,
    original_sr: int,
    zero_intervals: list[list[float]] | None = None,
    active_segments: list[dict[str, Any]] | None = None,
    max_silence_sec: float = MAX_DECODE_SILENCE_SEC,
) -> None:
    """
    Validate that no silent (zero-level) interval meets or exceeds max_silence_sec.
    Prevents malicious or malformed archives from triggering huge zero-fill allocations.
    Raises ValueError if an excessive silence duration or invalid timestamp is detected.
    """
    if zero_intervals is None and active_segments is None:
        return

    if zero_intervals is not None:
        for interval in zero_intervals:
            if len(interval) != 2:
                raise ValueError(f"Invalid zero_interval entry: {interval}")
            start_sec = float(interval[0])
            end_sec = float(interval[1])
            if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or start_sec < 0.0 or end_sec < start_sec:
                raise ValueError(f"Invalid zero_interval timestamps: [{start_sec}, {end_sec}]")
            dur = end_sec - start_sec
            if dur >= max_silence_sec:
                raise ValueError(
                    f"Silence interval ({dur:.2f}s) exceeds maximum allowed duration "
                    f"({max_silence_sec:.0f}s); refusing to decode."
                )

    total_sec = (
        (original_samples / original_sr)
        if (original_samples > 0 and original_sr > 0)
        else 0.0
    )

    if not active_segments:
        if total_sec >= max_silence_sec:
            raise ValueError(
                f"Silent audio duration ({total_sec:.2f}s) exceeds maximum allowed duration "
                f"({max_silence_sec:.0f}s); refusing to decode."
            )
        return

    sorted_segs = sorted(active_segments, key=lambda seg: float(seg.get("start_sec", 0.0)))
    cursor_sec = 0.0
    for seg in sorted_segs:
        seg_start = float(seg.get("start_sec", 0.0))
        seg_end = float(seg.get("end_sec", seg_start))
        if not (math.isfinite(seg_start) and math.isfinite(seg_end)) or seg_start < 0.0 or seg_end < seg_start:
            raise ValueError(f"Invalid active_segment timestamps: [{seg_start}, {seg_end}]")
        gap = seg_start - cursor_sec
        if gap >= max_silence_sec:
            raise ValueError(
                f"Silence gap ({gap:.2f}s) exceeds maximum allowed duration "
                f"({max_silence_sec:.0f}s); refusing to decode."
            )
        cursor_sec = max(cursor_sec, seg_end)

    trailing_gap = total_sec - cursor_sec
    if trailing_gap >= max_silence_sec:
        raise ValueError(
            f"Trailing silence ({trailing_gap:.2f}s) exceeds maximum allowed duration "
            f"({max_silence_sec:.0f}s); refusing to decode."
        )


def decode_with_filters(
    compressor: Any,
    codes: torch.Tensor,
    original_samples: int,
    original_sr: int,
    chunk_frames: int,
    overlap_frames: int,
    zero_intervals: list[list[float]] | None = None,
    active_segments: list[dict[str, Any]] | None = None,
    fade_ms: float = 0.0,
    max_silence_sec: float = MAX_DECODE_SILENCE_SEC,
) -> torch.Tensor:
    """
    Decode audio from codes, placing decoded active segments at their original
    timestamps and leaving zero-level intervals at 0.0.
    Falls back to standard decoding when no filter metadata is present.
    Raises ValueError if any silent interval is >= max_silence_sec.
    """
    target_sr = compressor.target_sample_rate()
    target_samples = (
        round(original_samples * target_sr / original_sr)
        if original_samples > 0 and original_sr > 0
        else None
    )

    # Legacy / unfiltered path
    if zero_intervals is None and active_segments is None:
        return compressor.decode(
            codes,
            chunk_frames=chunk_frames,
            samples=target_samples,
            overlap_frames=overlap_frames,
        )

    validate_decode_silence_duration(
        original_samples=original_samples,
        original_sr=original_sr,
        zero_intervals=zero_intervals,
        active_segments=active_segments,
        max_silence_sec=max_silence_sec,
    )

    num_channels = codes.shape[0] if codes.ndim >= 1 and codes.shape[0] > 0 else 1
    if target_samples is None or target_samples <= 0:
        return torch.zeros((num_channels, 0), dtype=torch.float32)

    out_wav = torch.zeros((num_channels, target_samples), dtype=torch.float32)

    # Entire file was zero-level
    if not active_segments or codes.numel() == 0:
        return out_wav

    fade_samples = int(round(target_sr * fade_ms / 1000.0)) if fade_ms > 0 else 0

    for seg in active_segments:
        s_frame = int(seg["start_frame"])
        e_frame = int(seg["end_frame"])
        if e_frame <= s_frame:
            continue

        seg_orig_samples = int(seg.get("orig_samples", 0))
        if seg_orig_samples > 0 and original_sr > 0:
            seg_target_samples = max(1, round(seg_orig_samples * target_sr / original_sr))
        else:
            seg_dur = float(seg["end_sec"]) - float(seg["start_sec"])
            seg_target_samples = max(1, round(seg_dur * target_sr))

        seg_codes = codes[..., s_frame:e_frame]
        rec_seg = compressor.decode(
            seg_codes,
            chunk_frames=chunk_frames,
            samples=seg_target_samples,
            overlap_frames=overlap_frames,
        )

        # Apply matching boundary fade so codec quantization noise at zero boundary is smoothed
        rec_seg = apply_boundary_fade(
            rec_seg,
            fade_samples=fade_samples,
            fade_in=bool(seg.get("fade_in", False)),
            fade_out=bool(seg.get("fade_out", False)),
        )

        start_pos = max(0, int(round(float(seg["start_sec"]) * target_sr)))
        if start_pos >= target_samples:
            continue
        write_len = min(rec_seg.shape[-1], target_samples - start_pos)
        if write_len > 0:
            out_wav[:, start_pos : start_pos + write_len] = rec_seg[:num_channels, :write_len]

    return out_wav
