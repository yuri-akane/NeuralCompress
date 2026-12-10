"""
ncmount_vfs.py
--------------
Lightweight, pure-stdlib virtual filesystem (VFS) and path router for `ncmount`.

Key design properties:
- Zero `torch` / neural codec imports: `ls`, `stat`, `find`, and text file reads
  execute at native speed using only Python's standard library (`lzma`, `struct`, `json`).
- Exposes `.nc` archives (v4/v5, raw or XZ-compressed) as virtual directories
  (with `.nc` stripped).
- Exposes all audio entries inside `.nc` (both `neural` and `ogg_passthrough`)
  as 16-bit PCM `.wav` files with O(1) precomputed sizes and on-the-fly
  44-byte RIFF/WAVE header synthesis.
- Enforces path sanitization and XZ decompression size limits against malformed
  or malicious archives.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import re
import struct
import threading
from typing import Any

NC_MAGIC = b"NCMP"
XZ_MAGIC = b"\xfd7zXZ\x00"
WAV_HEADER_SIZE = 44

# Guard against XZ bombs / corrupt archives (512 MB uncompressed limit)
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024

_SUSPICIOUS_RE = re.compile(
    r"[\x00-\x1f\x7f\u0080-\u009f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)


def sanitize_internal_rel_path(raw_name: str) -> str | None:
    """Normalize an archive-internal relative path and reject traversal/control chars."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    if _SUSPICIOUS_RE.search(raw_name):
        return None
    norm = raw_name.replace("\\", "/").strip()
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return None
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def to_virtual_wav_path(internal_rel_path: str, used_paths: set[str]) -> str:
    """
    Convert an archive audio entry path to a `.wav` virtual path.
    - If already `.wav` (case-insensitive), keep as-is unless colliding.
    - Otherwise replace extension with `.wav` (e.g. `bgm.ogg` -> `bgm.wav`).
    - Disambiguate collisions (e.g. if both `bgm.wav` and `bgm.ogg` exist).
    """
    p = PurePosixPath(internal_rel_path)
    parent = "" if str(p.parent) == "." else str(p.parent)
    stem, ext = os.path.splitext(p.name)

    if ext.lower() == ".wav":
        candidate_name = p.name
    else:
        candidate_name = f"{stem}.wav"

    candidate = f"{parent}/{candidate_name}" if parent else candidate_name
    if candidate not in used_paths:
        return candidate

    # Fallback: preserve original extension before .wav (e.g. bgm.ogg.wav)
    fallback_name = f"{p.name}.wav"
    fallback = f"{parent}/{fallback_name}" if parent else fallback_name
    if fallback not in used_paths:
        return fallback

    idx = 2
    while True:
        numbered_name = f"{stem}_{idx}.wav"
        numbered = f"{parent}/{numbered_name}" if parent else numbered_name
        if numbered not in used_paths:
            return numbered
        idx += 1


def build_wav_header(sample_rate: int, channels: int, data_size: int) -> bytes:
    """Synthesize a standard 44-byte 16-bit PCM RIFF/WAVE header."""
    sr = max(1, int(sample_rate))
    ch = max(1, int(channels))
    bits_per_sample = 16
    block_align = ch * (bits_per_sample // 8)
    byte_rate = sr * block_align
    riff_size = 36 + max(0, int(data_size))
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,              # PCM fmt chunk size
        1,               # AudioFormat = 1 (PCM)
        ch,
        sr,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        max(0, int(data_size)),
    )


@dataclass(frozen=True)
class VirtualAudioEntry:
    """Metadata for a virtual `.wav` file inside a `.nc` archive."""

    virtual_rel_path: str
    raw_filename: str
    storage_type: str
    wav_sample_rate: int
    channels: int
    target_samples: int
    wav_size: int
    entry_meta: dict[str, Any]


class NcArchiveIndex:
    """Lightweight index of a single `.nc` archive (no token tensors retained)."""

    def __init__(
        self,
        nc_path: Path,
        mtime_ns: int,
        file_size: int,
        metadata: dict[str, Any],
        text_files: dict[str, bytes],
        audio_entries: dict[str, VirtualAudioEntry],
    ) -> None:
        self.nc_path = nc_path
        self.mtime_ns = mtime_ns
        self.file_size = file_size
        self.metadata = metadata
        self.text_files = text_files
        self.audio_entries = audio_entries

        # {dir_rel: (set_of_subdirs, set_of_filenames)}
        self._dir_tree: dict[str, tuple[set[str], set[str]]] = {}
        self._build_dir_tree()

    def _build_dir_tree(self) -> None:
        tree: dict[str, tuple[set[str], set[str]]] = {"": (set(), set())}

        def _ensure_dir(d: str) -> None:
            if d not in tree:
                tree[d] = (set(), set())
            if d:
                parent = str(PurePosixPath(d).parent)
                if parent == ".":
                    parent = ""
                _ensure_dir(parent)
                tree[parent][0].add(PurePosixPath(d).name)

        for rel in self.text_files:
            p = PurePosixPath(rel)
            parent = "" if str(p.parent) == "." else str(p.parent)
            _ensure_dir(parent)
            tree[parent][1].add(p.name)

        for rel in self.audio_entries:
            p = PurePosixPath(rel)
            parent = "" if str(p.parent) == "." else str(p.parent)
            _ensure_dir(parent)
            tree[parent][1].add(p.name)

        self._dir_tree = tree

    def list_dir(self, internal_dir: str) -> tuple[list[str], list[str]] | None:
        """Return `(subdirs, files)` directly under `internal_dir`, or `None` if missing."""
        norm = internal_dir.strip("/")
        if norm not in self._dir_tree:
            return None
        subdirs, files = self._dir_tree[norm]
        return sorted(subdirs, key=str.lower), sorted(files, key=str.lower)

    def has_dir(self, internal_dir: str) -> bool:
        return internal_dir.strip("/") in self._dir_tree

    def get_text_file(self, internal_file: str) -> bytes | None:
        return self.text_files.get(internal_file.strip("/"))

    def get_audio_entry(self, internal_file: str) -> VirtualAudioEntry | None:
        return self.audio_entries.get(internal_file.strip("/"))


def _decompress_if_xz(raw_bytes: bytes, nc_path: Path, max_bytes: int) -> bytes:
    if not raw_bytes.startswith(XZ_MAGIC):
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Archive file too large: {nc_path}")
        return raw_bytes

    decompressor = lzma.LZMADecompressor()
    chunks: list[bytes] = []
    total = 0
    pos = 0
    step = 1024 * 1024
    while pos < len(raw_bytes):
        out = decompressor.decompress(raw_bytes[pos : pos + step])
        pos += step
        if out:
            total += len(out)
            if total > max_bytes:
                raise ValueError(f"Decompressed archive exceeds limit: {nc_path}")
            chunks.append(out)
    return b"".join(chunks)


def parse_nc_lightweight(
    nc_path: Path, max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES
) -> NcArchiveIndex:
    """Parse `.nc` metadata, `text_files`, and audio entry headers without importing `torch`."""
    stat = nc_path.stat()
    if stat.st_size > max_uncompressed_bytes:
        raise ValueError(f"Archive file too large: {nc_path}")

    raw_bytes = nc_path.read_bytes()
    data = _decompress_if_xz(raw_bytes, nc_path, max_uncompressed_bytes)

    if len(data) < 9 or data[:4] != NC_MAGIC:
        raise ValueError(f"Invalid .nc header: {nc_path}")

    meta_len = struct.unpack("<I", data[5:9])[0]
    meta_end = 9 + meta_len
    if len(data) < meta_end:
        raise ValueError(f"Corrupt .nc metadata length: {nc_path}")

    metadata = json.loads(data[9:meta_end].decode("utf-8"))
    payload = data[meta_end:]

    audio_meta = metadata.get("files", [])
    total_tokens_elements = sum(
        int(f.get("tokens_numel", 0))
        for f in audio_meta
        if f.get("storage_type", "neural") in ("neural", "ogg_hybrid")
    )
    total_tokens_bytes = total_tokens_elements * 2

    text_files: dict[str, bytes] = {}
    text_offset = total_tokens_bytes
    for t_meta in metadata.get("text_files", []):
        sz = int(t_meta.get("size", 0))
        t_bytes = payload[text_offset : text_offset + sz]
        text_offset += sz
        safe_rel = sanitize_internal_rel_path(t_meta.get("filename", ""))
        if safe_rel is not None:
            text_files[safe_rel] = t_bytes

    codec_sr = max(1, int(metadata.get("sample_rate", 24000)))
    used_paths: set[str] = set(text_files.keys())
    audio_entries: dict[str, VirtualAudioEntry] = {}

    for f_meta in audio_meta:
        raw_filename = f_meta.get("filename", "")
        safe_rel = sanitize_internal_rel_path(raw_filename)
        if safe_rel is None:
            continue

        storage_type = f_meta.get("storage_type", "neural")
        channels = max(1, int(f_meta.get("channels", 1)))
        original_sr = max(1, int(f_meta.get("original_sr", codec_sr)))
        original_samples = max(0, int(f_meta.get("original_samples", 0)))

        has_gate = ("zero_intervals" in f_meta) or ("active_segments" in f_meta) or (storage_type == "ogg_hybrid")
        if original_samples == 0 or (f_meta.get("is_empty", False) and not has_gate):
            target_samples = 0
        elif storage_type in ("ogg_passthrough", "ogg_hybrid"):
            target_samples = original_samples
        else:
            target_samples = round(original_samples * codec_sr / original_sr)

        wav_sr = original_sr if storage_type in ("ogg_passthrough", "ogg_hybrid") else codec_sr
        wav_size = WAV_HEADER_SIZE + (target_samples * channels * 2)

        virt_rel = to_virtual_wav_path(safe_rel, used_paths)
        used_paths.add(virt_rel)

        audio_entries[virt_rel] = VirtualAudioEntry(
            virtual_rel_path=virt_rel,
            raw_filename=raw_filename,
            storage_type=storage_type,
            wav_sample_rate=wav_sr,
            channels=channels,
            target_samples=target_samples,
            wav_size=wav_size,
            entry_meta=dict(f_meta),
        )

    return NcArchiveIndex(
        nc_path=nc_path,
        mtime_ns=stat.st_mtime_ns,
        file_size=stat.st_size,
        metadata=metadata,
        text_files=text_files,
        audio_entries=audio_entries,
    )


class NcIndexCache:
    """Thread-safe LRU cache for `NcArchiveIndex` instances."""

    def __init__(self, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._cache: OrderedDict[Path, NcArchiveIndex] = OrderedDict()

    def get(self, nc_path: Path) -> NcArchiveIndex:
        resolved = Path(os.path.abspath(str(nc_path)))
        stat = resolved.stat()

        with self._lock:
            cached = self._cache.get(resolved)
            if (
                cached is not None
                and cached.mtime_ns == stat.st_mtime_ns
                and cached.file_size == stat.st_size
            ):
                self._cache.move_to_end(resolved)
                return cached

        index = parse_nc_lightweight(resolved)

        with self._lock:
            self._cache[resolved] = index
            self._cache.move_to_end(resolved)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            return index

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


@dataclass(frozen=True)
class ResolvedPath:
    """Result of resolving a FUSE path against `source_dir` and `.nc` archives."""

    kind: str  # "real" | "nc_dir" | "nc_text" | "nc_audio"
    real_path: Path | None = None
    nc_path: Path | None = None
    internal_path: str = ""
    index: NcArchiveIndex | None = None
    audio_entry: VirtualAudioEntry | None = None


class VirtualRouter:
    """Resolves FUSE paths to either real filesystem paths or virtual `.nc` entries."""

    def __init__(self, source_dir: Path, index_cache: NcIndexCache | None = None) -> None:
        self.source_dir = Path(os.path.abspath(str(source_dir)))
        self.index_cache = index_cache or NcIndexCache()

    def resolve(self, fuse_path: str) -> ResolvedPath | None:
        rel_path = fuse_path.lstrip("/")
        if rel_path == "":
            return ResolvedPath(kind="real", real_path=self.source_dir)

        parts = [p for p in rel_path.split("/") if p]
        if any(p in (".", "..") for p in parts):
            return None

        real_target = self.source_dir.joinpath(*parts)
        try:
            st = os.lstat(real_target)
        except OSError:
            st = None

        if st is not None:
            # Hide `.nc` regular files themselves; they are exposed without `.nc` as virtual dirs
            if real_target.name.lower().endswith(".nc") and not os.path.isdir(real_target):
                return None
            return ResolvedPath(kind="real", real_path=real_target)

        # Real path does not exist: search ancestors for `<name>.nc`
        for idx in range(len(parts) - 1, -1, -1):
            prefix_parts = parts[: idx + 1]
            real_prefix = self.source_dir.joinpath(*prefix_parts)
            # Real directory/file takes precedence over `.nc` of the same stem
            if os.path.lexists(real_prefix):
                return None

            nc_candidate = real_prefix.parent / f"{real_prefix.name}.nc"
            if os.path.isfile(nc_candidate):
                internal_path = "/".join(parts[idx + 1 :])
                archive_idx = self.index_cache.get(nc_candidate)
                if internal_path == "":
                    return ResolvedPath(
                        kind="nc_dir",
                        nc_path=nc_candidate,
                        internal_path="",
                        index=archive_idx,
                    )
                if archive_idx.has_dir(internal_path):
                    return ResolvedPath(
                        kind="nc_dir",
                        nc_path=nc_candidate,
                        internal_path=internal_path,
                        index=archive_idx,
                    )
                if archive_idx.get_text_file(internal_path) is not None:
                    return ResolvedPath(
                        kind="nc_text",
                        nc_path=nc_candidate,
                        internal_path=internal_path,
                        index=archive_idx,
                    )
                audio_entry = archive_idx.get_audio_entry(internal_path)
                if audio_entry is not None:
                    return ResolvedPath(
                        kind="nc_audio",
                        nc_path=nc_candidate,
                        internal_path=internal_path,
                        index=archive_idx,
                        audio_entry=audio_entry,
                    )
                return None

        return None

    def list_real_dir(self, real_dir: Path) -> list[str]:
        """List directory entries, replacing `.nc` files with virtual directory names."""
        raw_entries = os.listdir(real_dir)
        non_nc_names: set[str] = set()
        for name in raw_entries:
            full = real_dir / name
            if not (name.lower().endswith(".nc") and os.path.isfile(full)):
                non_nc_names.add(name)

        result: list[str] = []
        seen_virtual: set[str] = set()
        for name in raw_entries:
            full = real_dir / name
            if name.lower().endswith(".nc") and os.path.isfile(full):
                virt_name = name[:-3]
                if not virt_name or virt_name in non_nc_names or virt_name in seen_virtual:
                    continue
                seen_virtual.add(virt_name)
                result.append(virt_name)
            else:
                result.append(name)
        return result
