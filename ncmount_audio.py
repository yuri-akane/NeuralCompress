"""
ncmount_audio.py
----------------
On-demand audio decoding, Singleflight deduplication, in-memory LRU caching,
and VRAM/OOM lifecycle management for `ncmount`.
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import io
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

from ncmount_vfs import VirtualAudioEntry, build_wav_header, sanitize_internal_rel_path

logger = logging.getLogger("ncmount.audio")


def _is_cuda_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


class _InFlightSlot:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.data: bytes | None = None
        self.error: BaseException | None = None


class NcAudioCacheManager:
    """
    Thread-safe on-demand WAV decoder & LRU cache for `.nc` audio entries.

    Features:
    - Singleflight: concurrent reads for the same audio entry share one decode.
    - In-memory LRU byte cache bounded by `max_cache_bytes`.
    - VRAM protection: `torch.inference_mode()`, immediate `.detach().cpu()`,
      periodic `torch.cuda.empty_cache()`, CUDA OOM -> CPU fallback, and an
      idle-timeout background thread that unloads neural codec models.
    """

    def __init__(
        self,
        device: str = "auto",
        max_cache_bytes: int = 512 * 1024 * 1024,
        max_archive_cache: int = 4,
        idle_unload_sec: float = 60.0,
        cuda_empty_cache_interval: int = 10,
        fallback_to_cpu_on_oom: bool = True,
        chunk_frames: int = 0,
        overlap_frames: int = 0,
    ) -> None:
        self.device_pref = device.lower()
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self.max_archive_cache = max(1, int(max_archive_cache))
        self.idle_unload_sec = float(idle_unload_sec)
        self.cuda_empty_cache_interval = max(0, int(cuda_empty_cache_interval))
        self.fallback_to_cpu_on_oom = bool(fallback_to_cpu_on_oom)
        self.chunk_frames = int(chunk_frames)
        self.overlap_frames = int(overlap_frames)

        self._cache_lock = threading.Lock()
        self._wav_cache: OrderedDict[tuple[str, str, int], bytes] = OrderedDict()
        self._cache_bytes = 0
        self._inflight: dict[tuple[str, str, int], _InFlightSlot] = {}

        self._decode_lock = threading.Lock()
        self._archive_cache: OrderedDict[str, tuple[dict[str, dict[str, Any]], dict[str, Any], int, int]] = OrderedDict()
        self._codec_cache: dict[tuple[str, str, str], Any] = {}
        self._decode_count = 0
        self._last_decode_ts = 0.0

        self._stop_event = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        if self.idle_unload_sec > 0:
            self._reaper_thread = threading.Thread(
                target=self._idle_reaper_loop,
                name="ncmount-vram-reaper",
                daemon=True,
            )
            self._reaper_thread.start()

    def shutdown(self) -> None:
        """Stop background idle-unload thread and release all caches."""
        self._stop_event.set()
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            self._reaper_thread.join(timeout=2.0)
        self.unload_models()
        with self._cache_lock:
            self._wav_cache.clear()
            self._cache_bytes = 0

    def unload_models(self) -> None:
        """Release cached neural codec models, unpacked archives, and CUDA VRAM."""
        with self._decode_lock:
            had_items = bool(self._codec_cache or self._archive_cache)
            self._codec_cache.clear()
            self._archive_cache.clear()
            if had_items:
                self._cleanup_cuda_cache(force=True)

    def _idle_reaper_loop(self) -> None:
        poll_interval = max(0.5, min(5.0, self.idle_unload_sec / 2.0))
        while not self._stop_event.wait(poll_interval):
            with self._decode_lock:
                has_models = bool(self._codec_cache or self._archive_cache)
                last_ts = self._last_decode_ts
            if has_models and last_ts > 0 and (time.monotonic() - last_ts) >= self.idle_unload_sec:
                # logger.info("Idle timeout (%.1fs) reached; unloading codec models and VRAM cache.", self.idle_unload_sec)
                self.unload_models()

    def _cleanup_cuda_cache(self, force: bool = False) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                if force:
                    gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _resolve_device(self) -> str:
        import torch

        if self.device_pref == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device_pref == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return self.device_pref

    def _get_archive_entries(
        self, nc_path: Path
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        from container import load_nc_archive

        real_key = os.path.realpath(str(nc_path))
        st = nc_path.stat()
        with self._decode_lock:
            cached = self._archive_cache.get(real_key)
            if cached is not None and cached[2] == st.st_mtime_ns and cached[3] == st.st_size:
                self._archive_cache.move_to_end(real_key)
                return cached[0], cached[1]

        unpacked_audio, _unpacked_text, metadata = load_nc_archive(nc_path)
        meta_files = metadata.get("files", [])
        entry_map: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(unpacked_audio):
            # Ensure filter metadata from container metadata is preserved
            if idx < len(meta_files):
                for extra_key in ("zero_intervals", "active_segments", "fade_ms"):
                    if extra_key in meta_files[idx] and extra_key not in item:
                        item[extra_key] = meta_files[idx][extra_key]
            safe_rel = sanitize_internal_rel_path(item.get("filename", ""))
            if safe_rel:
                entry_map[safe_rel] = item

        with self._decode_lock:
            self._archive_cache[real_key] = (entry_map, metadata, st.st_mtime_ns, st.st_size)
            self._archive_cache.move_to_end(real_key)
            while len(self._archive_cache) > self.max_archive_cache:
                self._archive_cache.popitem(last=False)
            return entry_map, metadata

    def _get_codec(self, codec_name: str, codec_params: dict[str, Any], device: str) -> Any:
        from neural_compress import create_codec

        params_key = str(sorted(codec_params.items()))
        cache_key = (codec_name, params_key, device)
        if cache_key not in self._codec_cache:
            self._codec_cache[cache_key] = create_codec(codec_name, device=device, **codec_params)
        return self._codec_cache[cache_key]

    @staticmethod
    def _fit_pcm_bytes(pcm_bytes: bytes, target_channels: int, target_samples: int) -> bytes:
        """Pad with zeros or truncate interleaved int16 PCM bytes to exact `target_samples`."""
        expected_bytes = max(0, target_samples) * max(1, target_channels) * 2
        if len(pcm_bytes) == expected_bytes:
            return pcm_bytes
        if len(pcm_bytes) > expected_bytes:
            return pcm_bytes[:expected_bytes]
        return pcm_bytes + b"\x00" * (expected_bytes - len(pcm_bytes))

    def _tensor_to_pcm_bytes(
        self,
        wav_tensor: Any,
        src_sr: int,
        target_sr: int,
        target_channels: int,
        target_samples: int,
    ) -> bytes:
        import torch

        if target_samples <= 0:
            return b""

        wav = wav_tensor.detach().cpu().to(torch.float32)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        if wav.shape[-1] == 0:
            return b"\x00" * (target_samples * target_channels * 2)

        cur_ch = wav.shape[0]
        if cur_ch != target_channels:
            if cur_ch == 1 and target_channels == 2:
                wav = wav.repeat(2, 1)
            elif cur_ch > target_channels:
                if target_channels == 1:
                    wav = wav.mean(dim=0, keepdim=True)
                else:
                    wav = wav[:target_channels, :]
            else:
                pad_ch = target_channels - cur_ch
                wav = torch.cat([wav, wav[-1:, :].repeat(pad_ch, 1)], dim=0)

        if src_sr != target_sr and src_sr > 0 and target_sr > 0:
            import torchaudio

            wav = torchaudio.functional.resample(wav, src_sr, target_sr)

        wav = wav.clamp(-1.0, 1.0)
        pcm_i16 = (wav * 32767.0).round().to(torch.int16)
        interleaved_bytes = pcm_i16.t().contiguous().numpy().astype("<i2", copy=False).tobytes()
        return self._fit_pcm_bytes(interleaved_bytes, target_channels, target_samples)

    def _decode_ogg_entry(
        self,
        item: dict[str, Any],
        entry: VirtualAudioEntry,
    ) -> bytes:
        ogg_data: bytes = item.get("ogg_data", b"")
        zero_intervals = item.get("zero_intervals")
        active_segments = item.get("active_segments")
        has_gate = zero_intervals is not None or active_segments is not None

        if not has_gate and len(ogg_data) > 0:
            import numpy as np
            import soundfile as sf

            audio_np, ogg_sr = sf.read(io.BytesIO(ogg_data), dtype="float32")
            if int(ogg_sr) == entry.wav_sample_rate:
                if audio_np.ndim == 1:
                    audio_np = audio_np[:, None]
                cur_ch = audio_np.shape[1]
                if cur_ch != entry.channels:
                    if cur_ch == 1 and entry.channels == 2:
                        audio_np = np.repeat(audio_np, 2, axis=1)
                    elif cur_ch > entry.channels:
                        audio_np = (
                            audio_np.mean(axis=1, keepdims=True)
                            if entry.channels == 1
                            else audio_np[:, : entry.channels]
                        )
                    else:
                        pad = np.repeat(audio_np[:, -1:], entry.channels - cur_ch, axis=1)
                        audio_np = np.concatenate([audio_np, pad], axis=1)
                pcm_i16 = np.rint(np.clip(audio_np, -1.0, 1.0) * 32767.0).astype("<i2")
                return self._fit_pcm_bytes(pcm_i16.tobytes(), entry.channels, entry.target_samples)

        from ogg_passthrough import decode_ogg_with_filters

        wav_t, ogg_sr = decode_ogg_with_filters(
            ogg_data=ogg_data,
            original_samples=int(item.get("original_samples", entry.target_samples)),
            original_sr=int(item.get("original_sr", entry.wav_sample_rate)),
            channels=entry.channels,
            zero_intervals=zero_intervals,
            active_segments=active_segments,
        )
        return self._tensor_to_pcm_bytes(
            wav_t,
            ogg_sr,
            entry.wav_sample_rate,
            entry.channels,
            entry.target_samples,
        )

    def _decode_neural_entry(
        self,
        item: dict[str, Any],
        metadata: dict[str, Any],
        entry: VirtualAudioEntry,
    ) -> bytes:
        import torch
        from config import AppConfig
        from encode_filters import decode_with_filters
        from neural_compress import CODEC_REGISTRY

        raw_codec_name = str(metadata.get("codec_name", "encodec")).lower()
        codec_name = (
            raw_codec_name
            if raw_codec_name in CODEC_REGISTRY
            else raw_codec_name.split("_")[0]
        )
        codec_params = metadata.get("codec_params", {})

        app_cfg = AppConfig()
        chunk_frames = self.chunk_frames or app_cfg.general.chunk_frames
        overlap_frames = self.overlap_frames or app_cfg.general.overlap_frames

        codes = item["codes"]
        original_samples = int(item.get("original_samples", 0))
        original_sr = int(item.get("original_sr", entry.wav_sample_rate))
        device = self._resolve_device()

        def _run_decode(dev: str) -> tuple[Any, int]:
            compressor = self._get_codec(codec_name, codec_params, dev)
            with torch.inference_mode():
                wav = decode_with_filters(
                    compressor=compressor,
                    codes=codes,
                    original_samples=original_samples,
                    original_sr=original_sr,
                    chunk_frames=chunk_frames,
                    overlap_frames=overlap_frames,
                    zero_intervals=item.get("zero_intervals"),
                    active_segments=item.get("active_segments"),
                    fade_ms=float(item.get("fade_ms", 0.0)),
                )
                src_sr = int(compressor.target_sample_rate())
                wav_cpu = wav.detach().cpu()
                del wav
                return wav_cpu, src_sr

        with self._decode_lock:
            try:
                wav_cpu, codec_sr = _run_decode(device)
            except Exception as exc:
                if (
                    device != "cpu"
                    and self.fallback_to_cpu_on_oom
                    and _is_cuda_oom_error(exc)
                ):
                    # logger.warning("CUDA OOM during decode; falling back to CPU.")
                    self._codec_cache.clear()
                    self._cleanup_cuda_cache(force=True)
                    wav_cpu, codec_sr = _run_decode("cpu")
                else:
                    raise

            self._decode_count += 1
            self._last_decode_ts = time.monotonic()
            if (
                device == "cuda"
                and self.cuda_empty_cache_interval > 0
                and (self._decode_count % self.cuda_empty_cache_interval == 0)
            ):
                self._cleanup_cuda_cache(force=False)

        pcm_bytes = self._tensor_to_pcm_bytes(
            wav_cpu,
            codec_sr,
            entry.wav_sample_rate,
            entry.channels,
            entry.target_samples,
        )
        del wav_cpu
        return pcm_bytes

    def _decode_ogg_hybrid_entry(
        self,
        item: dict[str, Any],
        metadata: dict[str, Any],
        entry: VirtualAudioEntry,
    ) -> bytes:
        import torch
        from config import AppConfig
        from neural_compress import CODEC_REGISTRY
        from ogg_passthrough import decode_ogg_hybrid

        raw_codec_name = str(metadata.get("codec_name", "encodec")).lower()
        codec_name = (
            raw_codec_name
            if raw_codec_name in CODEC_REGISTRY
            else raw_codec_name.split("_")[0]
        )
        codec_params = metadata.get("codec_params", {})

        app_cfg = AppConfig()
        chunk_frames = self.chunk_frames or app_cfg.general.chunk_frames
        overlap_frames = self.overlap_frames or app_cfg.general.overlap_frames

        codes = item["codes"]
        ogg_data: bytes = item.get("ogg_data", b"")
        original_samples = int(item.get("original_samples", entry.target_samples))
        original_sr = int(item.get("original_sr", entry.wav_sample_rate))
        channels = int(item.get("channels", entry.channels))
        device = self._resolve_device()

        def _run_decode(dev: str) -> tuple[Any, int]:
            compressor = self._get_codec(codec_name, codec_params, dev)
            with torch.inference_mode():
                wav, out_sr = decode_ogg_hybrid(
                    ogg_data=ogg_data,
                    codes=codes,
                    compressor=compressor,
                    original_samples=original_samples,
                    original_sr=original_sr,
                    channels=channels,
                    chunk_frames=chunk_frames,
                    overlap_frames=overlap_frames,
                    ogg_segments=item.get("ogg_segments"),
                    neural_segments=item.get("neural_segments"),
                    zero_intervals=item.get("zero_intervals"),
                    fade_ms=float(item.get("fade_ms", 0.0)),
                )
                wav_cpu = wav.detach().cpu()
                del wav
                return wav_cpu, out_sr

        with self._decode_lock:
            try:
                wav_cpu, out_sr = _run_decode(device)
            except Exception as exc:
                if (
                    device != "cpu"
                    and self.fallback_to_cpu_on_oom
                    and _is_cuda_oom_error(exc)
                ):
                    self._codec_cache.clear()
                    self._cleanup_cuda_cache(force=True)
                    wav_cpu, out_sr = _run_decode("cpu")
                else:
                    raise

            self._decode_count += 1
            self._last_decode_ts = time.monotonic()
            if (
                device == "cuda"
                and self.cuda_empty_cache_interval > 0
                and (self._decode_count % self.cuda_empty_cache_interval == 0)
            ):
                self._cleanup_cuda_cache(force=False)

        pcm_bytes = self._tensor_to_pcm_bytes(
            wav_cpu,
            out_sr,
            entry.wav_sample_rate,
            entry.channels,
            entry.target_samples,
        )
        del wav_cpu
        return pcm_bytes

    def _decode_to_wav_bytes(self, nc_path: Path, entry: VirtualAudioEntry) -> bytes:
        header = build_wav_header(
            entry.wav_sample_rate,
            entry.channels,
            entry.target_samples * entry.channels * 2,
        )
        has_gate = ("zero_intervals" in entry.entry_meta) or ("active_segments" in entry.entry_meta) or (entry.storage_type == "ogg_hybrid")
        if entry.target_samples == 0 or (entry.entry_meta.get("is_empty", False) and not has_gate):
            return header

        norm_rel = sanitize_internal_rel_path(entry.raw_filename)
        if not norm_rel:
            raise ValueError(f"Invalid internal audio path: {entry.raw_filename}")

        entry_map, metadata = self._get_archive_entries(nc_path)
        item = entry_map.get(norm_rel)
        if item is None:
            raise FileNotFoundError(
                f"Audio entry '{norm_rel}' not found in '{nc_path.name}'"
            )

        if entry.storage_type == "ogg_passthrough":
            pcm_bytes = self._decode_ogg_entry(item, entry)
        elif entry.storage_type == "ogg_hybrid":
            pcm_bytes = self._decode_ogg_hybrid_entry(item, metadata, entry)
        else:
            pcm_bytes = self._decode_neural_entry(item, metadata, entry)

        return header + pcm_bytes

    def get_wav_bytes(self, nc_path: Path, mtime_ns: int, entry: VirtualAudioEntry) -> bytes:
        """
        Return full 16-bit PCM WAV bytes for `entry`, using LRU cache and Singleflight.
        """
        cache_key = (os.path.realpath(str(nc_path)), entry.virtual_rel_path, mtime_ns)
        slot: _InFlightSlot | None = None
        is_owner = False

        with self._cache_lock:
            cached = self._wav_cache.get(cache_key)
            if cached is not None:
                self._wav_cache.move_to_end(cache_key)
                return cached

            slot = self._inflight.get(cache_key)
            if slot is None:
                slot = _InFlightSlot()
                self._inflight[cache_key] = slot
                is_owner = True

        if not is_owner:
            slot.event.wait()
            if slot.error is not None:
                raise slot.error
            assert slot.data is not None
            return slot.data

        try:
            wav_bytes = self._decode_to_wav_bytes(nc_path, entry)
            with self._cache_lock:
                if self.max_cache_bytes > 0 and len(wav_bytes) <= self.max_cache_bytes:
                    self._wav_cache[cache_key] = wav_bytes
                    self._wav_cache.move_to_end(cache_key)
                    self._cache_bytes += len(wav_bytes)
                    while self._cache_bytes > self.max_cache_bytes and self._wav_cache:
                        _, evicted = self._wav_cache.popitem(last=False)
                        self._cache_bytes -= len(evicted)
                slot.data = wav_bytes
            return wav_bytes
        except BaseException as exc:
            slot.error = exc
            raise
        finally:
            with self._cache_lock:
                self._inflight.pop(cache_key, None)
            slot.event.set()
