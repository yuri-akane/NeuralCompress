"""
ogg_passthrough.py - OGG Passthrough module for NeuralCompress.

Handles selection of files to bypass neural codec encoding, converting them
to OGG Vorbis in memory instead. Any input format (WAV, FLAC, MP3, OGG, etc.)
is decoded first, then re-encoded as OGG Vorbis bytes.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

import constants

if TYPE_CHECKING:
    import torch


def _get_audio_duration_sec(audio_file: Path) -> float:
    """Return audio duration in seconds without full decoding when possible."""
    try:
        if not audio_file.is_file() or audio_file.stat().st_size == 0:
            return 0.0
    except OSError:
        return 0.0

    try:
        import soundfile as sf

        info = sf.info(str(audio_file))
        if info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
        return 0.0
    except Exception:
        pass

    try:
        import torchaudio

        if hasattr(torchaudio, "info"):
            info = torchaudio.info(str(audio_file))
            if info.sample_rate > 0:
                return float(info.num_frames) / float(info.sample_rate)
    except Exception:
        pass

    try:
        from audio_decoder import load_audio_file

        waveform, sr = load_audio_file(audio_file)
        return float(waveform.shape[-1]) / float(sr) if sr > 0 else 0.0
    except Exception:
        return 0.0


def select_passthrough_files(
    files: list[Path],
    mode: str,
    percent: float,
    max_sec: float | None = None,
) -> tuple[set[Path], list[Path]]:
    """
    Split file list into OGG-passthrough set and neural-encode list.

    Files longer than ``max_sec`` (when provided and >= 0) are always routed
    to OGG passthrough so that only files with duration <= ``max_sec`` are
    eligible for neural codec compression. Remaining eligible files are then
    split according to ``mode`` and ``percent``.

    Args:
        files:   Full list of audio files to process.
        mode:    "largest"  - largest files by size get passthrough,
                 "smallest" - smallest files get passthrough,
                 "none"     - no passthrough (all neural).
        percent: Percentage (0.0–100.0) of eligible files to passthrough.
        max_sec: Maximum duration (seconds) allowed for neural encoding.
                 Files strictly longer than this go to OGG passthrough.

    Returns:
        (passthrough_paths, neural_paths)
        passthrough_paths: set[Path] of files to convert to OGG
        neural_paths:      list[Path] of files for neural codec (order preserved)
    """
    if mode == "none" or not files:
        return set(), list(files)

    passthrough_set: set[Path] = set()

    if max_sec is not None and max_sec >= 0.0:
        for f in files:
            if _get_audio_duration_sec(f) > max_sec:
                passthrough_set.add(f)

    candidates = [f for f in files if f not in passthrough_set]

    if candidates and percent > 0.0:
        n_total = len(candidates)
        n_passthrough = max(0, min(n_total, round(n_total * percent / 100.0)))

        if n_passthrough >= n_total:
            passthrough_set.update(candidates)
        elif n_passthrough > 0:
            # Sort by file size; handle missing files gracefully
            def file_size(p: Path) -> int:
                try:
                    return p.stat().st_size
                except OSError:
                    return 0

            sorted_files = sorted(candidates, key=file_size, reverse=(mode == "largest"))
            passthrough_set.update(sorted_files[:n_passthrough])

    neural_paths = [f for f in files if f not in passthrough_set]
    return passthrough_set, neural_paths


def encode_ogg_bytes(
    waveform: "torch.Tensor",
    sample_rate: int,
    quality: float = constants.ogg_passthrough_quality,
) -> bytes:
    """
    Encode a float32 waveform tensor [channels, samples] to OGG Vorbis bytes
    in memory using soundfile.

    Any input format is accepted because the caller already decoded the audio
    to a waveform tensor via load_audio_file(); this function only does the
    OGG re-encode step.

    Args:
        waveform:    torch.Tensor [channels, samples], dtype float32.
        sample_rate: Sample rate of the waveform.
        quality:     OGG quality 0.0 (smallest) – 1.0 (best quality).
                     Mapped to soundfile compression_level = 1.0 - quality.

    Returns:
        OGG Vorbis audio as raw bytes.
    """
    import soundfile as sf

    compression_level = float(max(0.0, min(1.0, 1.0 - quality)))
    channels = waveform.shape[0]

    # soundfile expects [samples] (mono) or [samples, channels] (multi)
    if channels == 1:
        audio_np = waveform.squeeze(0).cpu().numpy()
    else:
        audio_np = waveform.t().contiguous().cpu().numpy()

    buf = io.BytesIO()
    # Stream in 10-second blocks to prevent libsndfile buffer overflow on long audio
    chunk_samples = sample_rate * 10
    total_samples = audio_np.shape[0]

    with sf.SoundFile(
        buf,
        mode="w",
        samplerate=sample_rate,
        channels=channels,
        format="OGG",
        subtype="VORBIS",
        compression_level=compression_level,
    ) as f:
        for start in range(0, total_samples, chunk_samples):
            f.write(audio_np[start : start + chunk_samples])

    return buf.getvalue()


def load_passthrough_file(
    audio_file: Path,
    quality: float = constants.ogg_passthrough_quality,
) -> tuple[bytes, int, int, int]:
    """
    Load any supported audio file and return OGG Vorbis bytes plus metadata.

    Decodes the source file (WAV/FLAC/MP3/OGG/etc.) to a waveform tensor
    via audio_decoder.load_audio_file(), then re-encodes as OGG Vorbis.

    Args:
        audio_file: Path to any supported audio file.
        quality:    OGG quality 0.0–1.0.

    Returns:
        (ogg_bytes, original_sr, channels, original_samples)
    """
    from audio_decoder import load_audio_file

    waveform, original_sr = load_audio_file(audio_file)
    channels = waveform.shape[0]
    original_samples = waveform.shape[-1]

    if original_samples == 0:
        # Empty audio — return empty OGG bytes
        return b"", original_sr, channels, 0

    ogg_bytes = encode_ogg_bytes(waveform, original_sr, quality=quality)
    return ogg_bytes, original_sr, channels, original_samples


def encode_ogg_with_filters(
    waveform: "torch.Tensor",
    sample_rate: int,
    config: Any = None,
    quality: float | None = None,
) -> dict[str, Any]:
    """
    Encode a waveform tensor to OGG Vorbis bytes, applying the shared noise gate
    filter if enabled in config.filters (or constants).

    Returns a dict with:
        - 'ogg_data': bytes
        - 'zero_intervals': list[[start_sec, end_sec], ...] (when gate applied)
        - 'active_segments': list[dict] (when gate applied)
        - 'fade_ms': float (when gate applied)
    """
    import torch
    from encode_filters import FilterState, NoiseGateFilter

    pt_cfg = getattr(config, "ogg_passthrough", None) if config is not None else None
    filter_cfg = getattr(config, "filters", None) if config is not None else None
    q = quality if quality is not None else (
        getattr(pt_cfg, "quality", constants.ogg_passthrough_quality)
        if pt_cfg is not None
        else constants.ogg_passthrough_quality
    )
    enable_gate = (
        getattr(filter_cfg, "enable_noise_gate", constants.enable_noise_gate)
        if filter_cfg is not None
        else constants.enable_noise_gate
    )

    if waveform.shape[-1] == 0:
        return {"ogg_data": b""}

    if not enable_gate:
        return {"ogg_data": encode_ogg_bytes(waveform, sample_rate, quality=q)}

    thresh_db = (
        getattr(filter_cfg, "noise_gate_threshold_db", constants.noise_gate_threshold_db)
        if filter_cfg is not None
        else constants.noise_gate_threshold_db
    )
    min_dur_ms = (
        getattr(filter_cfg, "noise_gate_min_duration_ms", constants.noise_gate_min_duration_ms)
        if filter_cfg is not None
        else constants.noise_gate_min_duration_ms
    )
    fade_ms = (
        getattr(filter_cfg, "noise_gate_fade_ms", constants.noise_gate_fade_ms)
        if filter_cfg is not None
        else constants.noise_gate_fade_ms
    )

    state = FilterState(waveform=waveform, sample_rate=sample_rate)
    gate = NoiseGateFilter(
        threshold_db=thresh_db,
        min_duration_ms=min_dur_ms,
        fade_ms=fade_ms,
    )
    state = gate.apply(state)

    if not state.zero_intervals:
        return {"ogg_data": encode_ogg_bytes(waveform, sample_rate, quality=q)}

    zero_intervals_meta = [[round(s, 6), round(e, 6)] for s, e in state.zero_intervals]

    if not state.active_segments:
        return {
            "ogg_data": b"",
            "zero_intervals": zero_intervals_meta,
            "active_segments": [],
            "fade_ms": state.fade_ms,
        }

    seg_wavs = []
    active_segments_meta: list[dict[str, Any]] = []
    for seg in state.active_segments:
        seg_wavs.append(seg.waveform)
        active_segments_meta.append({
            "start_sec": round(seg.start_sec, 6),
            "end_sec": round(seg.end_sec, 6),
            "orig_samples": seg.orig_samples,
        })

    concat_wav = torch.cat(seg_wavs, dim=-1)
    ogg_bytes = encode_ogg_bytes(concat_wav, sample_rate, quality=q)

    return {
        "ogg_data": ogg_bytes,
        "zero_intervals": zero_intervals_meta,
        "active_segments": active_segments_meta,
        "fade_ms": state.fade_ms,
    }


def decode_ogg_with_filters(
    ogg_data: bytes,
    original_samples: int,
    original_sr: int,
    channels: int,
    zero_intervals: list[list[float]] | None = None,
    active_segments: list[dict[str, Any]] | None = None,
    max_silence_sec: float | None = None,
) -> tuple["torch.Tensor", int]:
    """
    Decode OGG Vorbis bytes and reconstruct zero-level intervals if present.
    Raises ValueError if any silent interval is >= max_silence_sec.

    Returns:
        (waveform [channels, samples], sample_rate)
    """
    import soundfile as sf
    import torch
    from encode_filters import MAX_DECODE_SILENCE_SEC, validate_decode_silence_duration

    if zero_intervals is not None or active_segments is not None:
        validate_decode_silence_duration(
            original_samples=original_samples,
            original_sr=original_sr,
            zero_intervals=zero_intervals,
            active_segments=active_segments,
            max_silence_sec=MAX_DECODE_SILENCE_SEC if max_silence_sec is None else max_silence_sec,
        )

    if len(ogg_data) == 0:
        if (zero_intervals is not None or active_segments is not None) and original_samples > 0:
            return torch.zeros((channels, original_samples), dtype=torch.float32), original_sr
        return torch.zeros((channels, 0), dtype=torch.float32), original_sr

    audio_np, ogg_sr = sf.read(io.BytesIO(ogg_data), dtype="float32")
    wav_t = torch.from_numpy(audio_np)
    wav_t = wav_t.unsqueeze(0) if wav_t.ndim == 1 else wav_t.t().contiguous()

    if zero_intervals is None and active_segments is None:
        return wav_t, int(ogg_sr)

    sr = int(ogg_sr) if ogg_sr > 0 else original_sr
    canvas = torch.zeros((wav_t.shape[0], original_samples), dtype=torch.float32)

    if not active_segments or wav_t.numel() == 0:
        return canvas, sr

    src_offset = 0
    total_src = wav_t.shape[-1]
    for seg in active_segments:
        seg_len = int(seg["orig_samples"])
        if seg_len <= 0 or src_offset >= total_src:
            continue
        take = min(seg_len, total_src - src_offset)
        dst_start = int(round(float(seg["start_sec"]) * sr))
        dst_start = max(0, min(dst_start, original_samples))
        dst_end = min(dst_start + take, original_samples)
        actual_take = dst_end - dst_start
        if actual_take > 0:
            canvas[:, dst_start:dst_end] = wav_t[:, src_offset : src_offset + actual_take]
        src_offset += take

    return canvas, sr


def load_passthrough_with_filters(
    audio_file: Path,
    config: Any = None,
) -> tuple[dict[str, Any], int, int, int]:
    """
    Load an audio file and encode it as OGG Vorbis with optional noise gate filtering.

    Returns:
        (encode_result_dict, original_sr, channels, original_samples)
    """
    from audio_decoder import load_audio_file

    waveform, original_sr = load_audio_file(audio_file)
    channels = waveform.shape[0]
    original_samples = waveform.shape[-1]

    res = encode_ogg_with_filters(waveform, original_sr, config=config)
    return res, original_sr, channels, original_samples


def _resolve_hybrid_settings(
    config: Any = None,
    quality: float | None = None,
    tail_neural_sec: float | None = None,
    crossfade_ms: float | None = None,
) -> tuple[float, float, float]:
    """Resolve (quality, tail_neural_sec, crossfade_ms) from config or constants."""
    pt_cfg = getattr(config, "ogg_passthrough", None) if config is not None else None
    q = (
        quality
        if quality is not None
        else (
            getattr(pt_cfg, "quality", constants.ogg_passthrough_quality)
            if pt_cfg is not None
            else constants.ogg_passthrough_quality
        )
    )
    tail_sec = (
        tail_neural_sec
        if tail_neural_sec is not None
        else (
            getattr(
                pt_cfg,
                "tail_neural_sec",
                getattr(constants, "ogg_passthrough_tail_neural_sec", 20.0),
            )
            if pt_cfg is not None
            else getattr(constants, "ogg_passthrough_tail_neural_sec", 20.0)
        )
    )
    cf_ms = (
        crossfade_ms
        if crossfade_ms is not None
        else (
            getattr(
                pt_cfg,
                "crossfade_ms",
                getattr(constants, "ogg_passthrough_crossfade_ms", 50.0),
            )
            if pt_cfg is not None
            else getattr(constants, "ogg_passthrough_crossfade_ms", 50.0)
        )
    )
    return float(q), float(tail_sec), max(0.0, float(cf_ms))


def prepare_hybrid_passthrough_plan(
    waveform: "torch.Tensor",
    sample_rate: int,
    config: Any = None,
    quality: float | None = None,
    tail_neural_sec: float | None = None,
    crossfade_ms: float | None = None,
) -> dict[str, Any]:
    """
    Prepare a codec-independent passthrough/hybrid encoding plan.

    For each active segment (after optional NoiseGateFilter):
      - If segment length <= tail_neural_sec, the entire segment is routed to neural encoding.
      - Otherwise, the leading part is encoded as OGG Vorbis and the trailing
        tail_neural_sec is routed to neural encoding, with an overlap region of
        crossfade_ms at the junction for seamless fade-out/fade-in blending.
    """
    import torch
    from encode_filters import ActiveSegment, apply_encode_filters

    q, tail_sec, cf_ms = _resolve_hybrid_settings(
        config=config,
        quality=quality,
        tail_neural_sec=tail_neural_sec,
        crossfade_ms=crossfade_ms,
    )

    total_samples = waveform.shape[-1]
    channels = waveform.shape[0]
    if total_samples == 0 or sample_rate <= 0:
        return {"mode": "empty", "ogg_data": b"", "channels": channels}

    if tail_sec <= 0.0:
        res = encode_ogg_with_filters(waveform, sample_rate, config=config, quality=q)
        return {"mode": "ogg_only", "channels": channels, **res}

    state = apply_encode_filters(waveform, sample_rate, config)
    has_gate = bool(state.zero_intervals) or bool(state.active_segments)

    if has_gate and state.zero_intervals and not state.active_segments:
        zero_intervals_meta = [[round(s, 6), round(e, 6)] for s, e in state.zero_intervals]
        return {
            "mode": "ogg_only",
            "channels": channels,
            "ogg_data": b"",
            "zero_intervals": zero_intervals_meta,
            "active_segments": [],
            "fade_ms": state.fade_ms,
        }

    if has_gate and state.active_segments:
        active_segs = state.active_segments
    else:
        active_segs = [
            ActiveSegment(
                waveform=waveform,
                start_sec=0.0,
                end_sec=total_samples / sample_rate,
                orig_samples=total_samples,
                fade_in=False,
                fade_out=False,
            )
        ]

    zero_intervals_meta = (
        [[round(s, 6), round(e, 6)] for s, e in state.zero_intervals]
        if state.zero_intervals
        else None
    )

    tail_samples = max(1, int(round(tail_sec * sample_rate)))
    fade_samples = int(round(cf_ms / 1000.0 * sample_rate)) if cf_ms > 0.0 else 0

    ogg_plan: list[dict[str, Any]] = []
    neural_plan: list[dict[str, Any]] = []

    for seg in active_segs:
        seg_len = seg.orig_samples
        if seg_len <= 0:
            continue

        if seg_len <= tail_samples:
            neural_plan.append({
                "waveform": seg.waveform,
                "start_sec": round(seg.start_sec, 6),
                "end_sec": round(seg.end_sec, 6),
                "orig_samples": seg_len,
                "fade_in": seg.fade_in,
                "fade_out": seg.fade_out,
                "crossfade_in_samples": 0,
            })
        else:
            split_idx = seg_len - tail_samples
            ov_samples = min(fade_samples, split_idx, tail_samples) if fade_samples > 0 else 0
            ogg_len = split_idx + ov_samples
            ogg_wav = seg.waveform[:, :ogg_len]
            neural_wav = seg.waveform[:, split_idx:]

            split_sec = seg.start_sec + (split_idx / sample_rate)
            ogg_end_sec = seg.start_sec + (ogg_len / sample_rate)

            ogg_plan.append({
                "waveform": ogg_wav,
                "start_sec": round(seg.start_sec, 6),
                "end_sec": round(ogg_end_sec, 6),
                "orig_samples": ogg_len,
                "fade_in": seg.fade_in,
                "fade_out": False,
                "crossfade_out_samples": ov_samples,
            })
            neural_plan.append({
                "waveform": neural_wav,
                "start_sec": round(split_sec, 6),
                "end_sec": round(seg.end_sec, 6),
                "orig_samples": seg_len - split_idx,
                "fade_in": False,
                "fade_out": seg.fade_out,
                "crossfade_in_samples": ov_samples,
            })

    if not ogg_plan:
        return {
            "mode": "neural_only",
            "channels": channels,
            "neural_plan": neural_plan,
            "zero_intervals": zero_intervals_meta,
            "fade_ms": state.fade_ms,
        }

    concat_ogg = torch.cat([p["waveform"] for p in ogg_plan], dim=-1)
    ogg_data = encode_ogg_bytes(concat_ogg, sample_rate, quality=q)
    ogg_segments_meta = [
        {k: v for k, v in p.items() if k != "waveform"}
        for p in ogg_plan
    ]

    return {
        "mode": "hybrid",
        "channels": channels,
        "ogg_data": ogg_data,
        "ogg_segments": ogg_segments_meta,
        "neural_plan": neural_plan,
        "zero_intervals": zero_intervals_meta,
        "fade_ms": state.fade_ms,
        "crossfade_ms": cf_ms,
    }


def encode_hybrid_with_plan(
    plan: dict[str, Any],
    compressor: Any,
    sample_rate: int,
    chunk_sec: float,
) -> dict[str, Any]:
    """Execute neural encoding on a prepared passthrough/hybrid plan."""
    import torch
    from container import STORAGE_NEURAL, STORAGE_OGG_HYBRID, STORAGE_OGG_PASSTHROUGH

    mode = plan["mode"]
    if mode == "empty":
        return {
            "storage_type": STORAGE_OGG_PASSTHROUGH,
            "ogg_data": b"",
            "channels": plan.get("channels", 1),
        }

    if mode == "ogg_only":
        res: dict[str, Any] = {
            "storage_type": STORAGE_OGG_PASSTHROUGH,
            "ogg_data": plan["ogg_data"],
            "channels": plan.get("channels", 1),
        }
        if "zero_intervals" in plan:
            res["zero_intervals"] = plan["zero_intervals"]
            res["active_segments"] = plan["active_segments"]
            res["fade_ms"] = plan.get("fade_ms", 0.0)
        return res

    neural_plan = plan["neural_plan"]
    seg_codes_list: list[torch.Tensor] = []
    neural_segments_meta: list[dict[str, Any]] = []
    frame_cursor = 0
    num_channels = plan.get("channels", 1)

    for seg in neural_plan:
        seg_codes = compressor.encode(seg["waveform"], sample_rate, chunk_sec=chunk_sec, mono=False)
        n_frames = seg_codes.shape[-1]
        seg_codes_list.append(seg_codes)
        neural_segments_meta.append({
            "start_sec": seg["start_sec"],
            "end_sec": seg["end_sec"],
            "start_frame": frame_cursor,
            "end_frame": frame_cursor + n_frames,
            "orig_samples": seg["orig_samples"],
            "fade_in": seg["fade_in"],
            "fade_out": seg["fade_out"],
            "crossfade_in_samples": seg["crossfade_in_samples"],
        })
        frame_cursor += n_frames

    combined_codes = (
        torch.cat(seg_codes_list, dim=-1)
        if seg_codes_list
        else torch.empty((num_channels, 0, 0), dtype=torch.int16)
    )
    out_channels = combined_codes.shape[0] if combined_codes.ndim >= 1 else num_channels

    if mode == "neural_only":
        res = {
            "storage_type": STORAGE_NEURAL,
            "codes": combined_codes,
            "channels": out_channels,
        }
        if plan.get("zero_intervals") is not None:
            res["zero_intervals"] = plan["zero_intervals"]
            res["active_segments"] = neural_segments_meta
            res["fade_ms"] = plan.get("fade_ms", 0.0)
        return res

    # mode == "hybrid"
    res = {
        "storage_type": STORAGE_OGG_HYBRID,
        "ogg_data": plan["ogg_data"],
        "codes": combined_codes,
        "channels": out_channels,
        "ogg_segments": plan["ogg_segments"],
        "neural_segments": neural_segments_meta,
        "crossfade_ms": plan.get("crossfade_ms", 0.0),
    }
    if plan.get("zero_intervals") is not None:
        res["zero_intervals"] = plan["zero_intervals"]
        res["fade_ms"] = plan.get("fade_ms", 0.0)
    return res


def encode_passthrough_hybrid(
    waveform: "torch.Tensor",
    sample_rate: int,
    compressor: Any,
    chunk_sec: float,
    mono: bool = False,
    config: Any = None,
) -> dict[str, Any]:
    """
    Encode a passthrough waveform with optional tail neural encoding and noise gate.
    """
    work_wav = waveform.mean(dim=0, keepdim=True) if (mono and waveform.shape[0] > 1) else waveform
    plan = prepare_hybrid_passthrough_plan(work_wav, sample_rate, config=config)
    return encode_hybrid_with_plan(plan, compressor, sample_rate, chunk_sec=chunk_sec)


def decode_ogg_hybrid(
    ogg_data: bytes,
    codes: "torch.Tensor",
    compressor: Any,
    original_samples: int,
    original_sr: int,
    channels: int,
    chunk_frames: int,
    overlap_frames: int,
    ogg_segments: list[dict[str, Any]] | None = None,
    neural_segments: list[dict[str, Any]] | None = None,
    zero_intervals: list[list[float]] | None = None,
    fade_ms: float = 0.0,
    max_silence_sec: float | None = None,
) -> tuple["torch.Tensor", int]:
    """
    Decode a hybrid (OGG + Neural) entry back to a single waveform at original_sr,
    synthesizing linear fade-out / fade-in crossfades at the OGG/Neural junctions.
    """
    import soundfile as sf
    import torch
    from encode_filters import (
        MAX_DECODE_SILENCE_SEC,
        apply_boundary_fade,
        validate_decode_silence_duration,
    )

    if zero_intervals is not None:
        validate_decode_silence_duration(
            original_samples=original_samples,
            original_sr=original_sr,
            zero_intervals=zero_intervals,
            active_segments=(ogg_segments or []) + (neural_segments or []),
            max_silence_sec=MAX_DECODE_SILENCE_SEC if max_silence_sec is None else max_silence_sec,
        )

    if original_samples <= 0 or original_sr <= 0:
        return torch.zeros((channels, 0), dtype=torch.float32), original_sr

    canvas = torch.zeros((channels, original_samples), dtype=torch.float32)
    gate_fade_samples = int(round(original_sr * fade_ms / 1000.0)) if fade_ms > 0 else 0

    # 1. Decode and place OGG segments
    if ogg_data and ogg_segments:
        audio_np, ogg_sr = sf.read(io.BytesIO(ogg_data), dtype="float32")
        ogg_wav = torch.from_numpy(audio_np)
        ogg_wav = ogg_wav.unsqueeze(0) if ogg_wav.ndim == 1 else ogg_wav.t().contiguous()
        if int(ogg_sr) != original_sr and int(ogg_sr) > 0:
            import torchaudio
            ogg_wav = torchaudio.functional.resample(ogg_wav, int(ogg_sr), original_sr)

        src_offset = 0
        total_src = ogg_wav.shape[-1]
        for seg in ogg_segments:
            seg_len = int(seg["orig_samples"])
            if seg_len <= 0 or src_offset >= total_src:
                continue
            take = min(seg_len, total_src - src_offset)
            seg_t = ogg_wav[:channels, src_offset : src_offset + take].clone()
            src_offset += take

            if seg.get("fade_in", False) and gate_fade_samples > 0:
                seg_t = apply_boundary_fade(seg_t, fade_samples=gate_fade_samples, fade_in=True)

            cf_out = int(seg.get("crossfade_out_samples", 0))
            if cf_out > 0 and seg_t.shape[-1] > 0:
                n_cf = min(cf_out, seg_t.shape[-1])
                ramp_out = torch.linspace(1.0, 0.0, n_cf, dtype=seg_t.dtype, device=seg_t.device)
                seg_t[..., -n_cf:] *= ramp_out

            dst_start = max(0, min(int(round(float(seg["start_sec"]) * original_sr)), original_samples))
            dst_end = min(dst_start + seg_t.shape[-1], original_samples)
            actual_take = dst_end - dst_start
            if actual_take > 0:
                canvas[: seg_t.shape[0], dst_start:dst_end] += seg_t[:, :actual_take]

    # 2. Decode and place Neural segments
    if neural_segments and codes.numel() > 0:
        codec_sr = int(compressor.target_sample_rate())
        for seg in neural_segments:
            s_frame = int(seg["start_frame"])
            e_frame = int(seg["end_frame"])
            if e_frame <= s_frame:
                continue

            seg_orig_samples = int(seg.get("orig_samples", 0))
            if seg_orig_samples > 0 and original_sr > 0:
                seg_target_samples = max(1, round(seg_orig_samples * codec_sr / original_sr))
            else:
                seg_dur = float(seg["end_sec"]) - float(seg["start_sec"])
                seg_target_samples = max(1, round(seg_dur * codec_sr))
                seg_orig_samples = max(1, round(seg_dur * original_sr))

            seg_codes = codes[..., s_frame:e_frame]
            rec_seg = compressor.decode(
                seg_codes,
                chunk_frames=chunk_frames,
                samples=seg_target_samples,
                overlap_frames=overlap_frames,
            )

            if codec_sr != original_sr and codec_sr > 0 and original_sr > 0:
                import torchaudio
                rec_seg = torchaudio.functional.resample(rec_seg, codec_sr, original_sr)

            # Trim or pad to exact seg_orig_samples at original_sr
            if rec_seg.shape[-1] > seg_orig_samples:
                rec_seg = rec_seg[..., :seg_orig_samples]
            elif rec_seg.shape[-1] < seg_orig_samples:
                pad_len = seg_orig_samples - rec_seg.shape[-1]
                rec_seg = torch.nn.functional.pad(rec_seg, (0, pad_len))

            if seg.get("fade_out", False) and gate_fade_samples > 0:
                rec_seg = apply_boundary_fade(rec_seg, fade_samples=gate_fade_samples, fade_out=True)

            cf_in = int(seg.get("crossfade_in_samples", 0))
            if cf_in > 0 and rec_seg.shape[-1] > 0:
                n_cf = min(cf_in, rec_seg.shape[-1])
                ramp_in = torch.linspace(0.0, 1.0, n_cf, dtype=rec_seg.dtype, device=rec_seg.device)
                rec_seg[..., :n_cf] *= ramp_in

            dst_start = max(0, min(int(round(float(seg["start_sec"]) * original_sr)), original_samples))
            dst_end = min(dst_start + rec_seg.shape[-1], original_samples)
            actual_take = dst_end - dst_start
            if actual_take > 0:
                canvas[: rec_seg.shape[0], dst_start:dst_end] += rec_seg[:channels, :actual_take]

    return canvas, original_sr
