#!/usr/bin/env python3
"""
ncmount.py
----------
Read-only FUSE filesystem ("compressed folder") that transparently mounts
NeuralCompress (`.nc`) archives as virtual directories containing `.bms`/text
files and on-demand decoded 16-bit PCM `.wav` files, while passing through all
normal files and directories.

Usage:
    python3 ncmount.py <source_dir> <mountpoint> [options]
    fusermount -u <mountpoint>   # or: umount <mountpoint>
"""

from __future__ import annotations

import argparse
import errno
import logging
import os
from pathlib import Path
import stat
import sys
import threading
from typing import Any

# Ensure NeuralCompress root is importable regardless of working directory
_ROOT_DIR = Path(__file__).resolve().parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from ncmount_audio import NcAudioCacheManager
from ncmount_vfs import (
    WAV_HEADER_SIZE,
    NcIndexCache,
    ResolvedPath,
    VirtualRouter,
    build_wav_header,
)

try:
    from fuse import FUSE, FuseOSError, Operations
except ImportError:  # pragma: no cover - tested via graceful fallback
    FUSE = None  # type: ignore[assignment]

    class FuseOSError(OSError):  # type: ignore[no-redef]
        def __init__(self, errno_val: int) -> None:
            super().__init__(errno_val, os.strerror(errno_val))
            self.errno = errno_val

    class Operations:  # type: ignore[no-redef]
        pass


logger = logging.getLogger("ncmount")


def _lstat_to_dict(st: os.stat_result) -> dict[str, Any]:
    return {
        "st_mode": st.st_mode,
        "st_nlink": st.st_nlink,
        "st_size": st.st_size,
        "st_ctime": st.st_ctime,
        "st_mtime": st.st_mtime,
        "st_atime": st.st_atime,
        "st_uid": st.st_uid,
        "st_gid": st.st_gid,
    }


def _virtual_stat(
    is_dir: bool,
    size: int,
    mtime_ns: int,
    uid: int,
    gid: int,
) -> dict[str, Any]:
    mtime_sec = mtime_ns / 1_000_000_000.0
    mode = (stat.S_IFDIR | 0o555) if is_dir else (stat.S_IFREG | 0o444)
    return {
        "st_mode": mode,
        "st_nlink": 2 if is_dir else 1,
        "st_size": int(size),
        "st_ctime": mtime_sec,
        "st_mtime": mtime_sec,
        "st_atime": mtime_sec,
        "st_uid": uid,
        "st_gid": gid,
    }


class NcMountFS(Operations):
    """Read-only FUSE `Operations` exposing `.nc` archives as virtual folders."""

    def __init__(
        self,
        source_dir: Path,
        router: VirtualRouter | None = None,
        audio_manager: NcAudioCacheManager | None = None,
    ) -> None:
        self.source_dir = Path(os.path.abspath(str(source_dir)))
        self.router = router or VirtualRouter(self.source_dir)
        self.audio_manager = audio_manager or NcAudioCacheManager()
        self._uid = os.getuid()
        self._gid = os.getgid()

        self._fh_lock = threading.Lock()
        self._real_fhs: set[int] = set()
        self._next_virt_fh = -1

    def _resolve_or_enoent(self, path: str) -> ResolvedPath:
        try:
            resolved = self.router.resolve(path)
        except Exception as exc:
            logger.error("Failed to resolve '%s': %s", path, exc)
            raise FuseOSError(errno.EIO) from exc
        if resolved is None:
            raise FuseOSError(errno.ENOENT)
        return resolved

    def getattr(self, path: str, fh: int | None = None) -> dict[str, Any]:
        resolved = self._resolve_or_enoent(path)
        if resolved.kind == "real":
            assert resolved.real_path is not None
            try:
                return _lstat_to_dict(os.lstat(resolved.real_path))
            except OSError as exc:
                raise FuseOSError(exc.errno or errno.ENOENT) from exc

        assert resolved.index is not None
        mtime_ns = resolved.index.mtime_ns
        if resolved.kind == "nc_dir":
            return _virtual_stat(True, 0, mtime_ns, self._uid, self._gid)
        if resolved.kind == "nc_text":
            data = resolved.index.get_text_file(resolved.internal_path)
            if data is None:
                raise FuseOSError(errno.ENOENT)
            return _virtual_stat(False, len(data), mtime_ns, self._uid, self._gid)
        if resolved.kind == "nc_audio":
            assert resolved.audio_entry is not None
            return _virtual_stat(
                False, resolved.audio_entry.wav_size, mtime_ns, self._uid, self._gid
            )
        raise FuseOSError(errno.ENOENT)

    def readdir(self, path: str, fh: int | None = None) -> list[str]:
        resolved = self._resolve_or_enoent(path)
        entries = [".", ".."]
        if resolved.kind == "real":
            assert resolved.real_path is not None
            if not os.path.isdir(resolved.real_path):
                raise FuseOSError(errno.ENOTDIR)
            entries.extend(self.router.list_real_dir(resolved.real_path))
            return entries

        if resolved.kind == "nc_dir":
            assert resolved.index is not None
            listed = resolved.index.list_dir(resolved.internal_path)
            if listed is None:
                raise FuseOSError(errno.ENOENT)
            subdirs, files = listed
            entries.extend(subdirs)
            entries.extend(files)
            return entries

        raise FuseOSError(errno.ENOTDIR)

    def readlink(self, path: str) -> str:
        resolved = self._resolve_or_enoent(path)
        if resolved.kind != "real" or resolved.real_path is None:
            raise FuseOSError(errno.EINVAL)
        try:
            return os.readlink(resolved.real_path)
        except OSError as exc:
            raise FuseOSError(exc.errno or errno.EINVAL) from exc

    def access(self, path: str, mode: int) -> int:
        if mode & os.W_OK:
            raise FuseOSError(errno.EROFS)
        resolved = self._resolve_or_enoent(path)
        if resolved.kind == "real" and resolved.real_path is not None:
            if not os.access(resolved.real_path, mode):
                raise FuseOSError(errno.EACCES)
        return 0

    def open(self, path: str, flags: int) -> int:
        acc_mode = flags & os.O_ACCMODE
        if acc_mode != os.O_RDONLY or (flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)):
            raise FuseOSError(errno.EROFS)

        resolved = self._resolve_or_enoent(path)
        if resolved.kind == "real":
            assert resolved.real_path is not None
            try:
                fd = os.open(resolved.real_path, os.O_RDONLY)
            except OSError as exc:
                raise FuseOSError(exc.errno or errno.EACCES) from exc
            with self._fh_lock:
                self._real_fhs.add(fd)
            return fd

        if resolved.kind in ("nc_text", "nc_audio"):
            with self._fh_lock:
                fh = self._next_virt_fh
                self._next_virt_fh -= 1
            return fh

        raise FuseOSError(errno.EISDIR)

    def read(self, path: str, size: int, offset: int, fh: int) -> bytes:
        if offset < 0 or size < 0:
            raise FuseOSError(errno.EINVAL)

        with self._fh_lock:
            is_real_fh = fh in self._real_fhs

        if is_real_fh:
            try:
                return os.pread(fh, size, offset)
            except OSError as exc:
                raise FuseOSError(exc.errno or errno.EIO) from exc

        resolved = self._resolve_or_enoent(path)
        if resolved.kind == "real" and resolved.real_path is not None:
            with open(resolved.real_path, "rb") as f:
                f.seek(offset)
                return f.read(size)

        if resolved.kind == "nc_text":
            assert resolved.index is not None
            data = resolved.index.get_text_file(resolved.internal_path)
            if data is None:
                raise FuseOSError(errno.ENOENT)
            return data[offset : offset + size]

        if resolved.kind == "nc_audio":
            assert resolved.nc_path is not None
            assert resolved.index is not None
            assert resolved.audio_entry is not None
            entry = resolved.audio_entry

            if offset >= entry.wav_size or size == 0:
                return b""

            # Fast path: header-only probe (first 44 bytes) without neural decode
            if offset + size <= WAV_HEADER_SIZE:
                header = build_wav_header(
                    entry.wav_sample_rate,
                    entry.channels,
                    entry.target_samples * entry.channels * 2,
                )
                return header[offset : offset + size]

            try:
                wav_bytes = self.audio_manager.get_wav_bytes(
                    resolved.nc_path,
                    resolved.index.mtime_ns,
                    entry,
                )
            except Exception as exc:
                logger.exception("Failed to decode '%s': %s", path, exc)
                raise FuseOSError(errno.EIO) from exc
            return wav_bytes[offset : offset + size]

        raise FuseOSError(errno.ENOENT)

    def release(self, path: str, fh: int) -> int:
        with self._fh_lock:
            is_real_fh = fh in self._real_fhs
            if is_real_fh:
                self._real_fhs.discard(fh)
        if is_real_fh:
            try:
                os.close(fh)
            except OSError:
                pass
        return 0

    def statfs(self, path: str) -> dict[str, int]:
        try:
            stv = os.statvfs(self.source_dir)
            return {
                key: getattr(stv, key)
                for key in (
                    "f_bavail",
                    "f_bfree",
                    "f_blocks",
                    "f_bsize",
                    "f_favail",
                    "f_ffree",
                    "f_files",
                    "f_flag",
                    "f_frsize",
                    "f_namemax",
                )
            }
        except OSError as exc:
            raise FuseOSError(exc.errno or errno.EIO) from exc

    def destroy(self, path: str) -> None:
        self.audio_manager.shutdown()

    # --- Explicit Read-Only rejections ---
    def write(self, path: str, data: bytes, offset: int, fh: int) -> int:
        raise FuseOSError(errno.EROFS)

    def create(self, path: str, mode: int, fi: Any = None) -> int:
        raise FuseOSError(errno.EROFS)

    def mkdir(self, path: str, mode: int) -> int:
        raise FuseOSError(errno.EROFS)

    def rmdir(self, path: str) -> int:
        raise FuseOSError(errno.EROFS)

    def unlink(self, path: str) -> int:
        raise FuseOSError(errno.EROFS)

    def rename(self, old: str, new: str) -> int:
        raise FuseOSError(errno.EROFS)

    def truncate(self, path: str, length: int, fh: int | None = None) -> int:
        raise FuseOSError(errno.EROFS)

    def chmod(self, path: str, mode: int) -> int:
        raise FuseOSError(errno.EROFS)

    def chown(self, path: str, uid: int, gid: int) -> int:
        raise FuseOSError(errno.EROFS)

    def utimens(self, path: str, times: Any = None) -> int:
        raise FuseOSError(errno.EROFS)

    def symlink(self, target: str, source: str) -> int:
        raise FuseOSError(errno.EROFS)

    def link(self, target: str, source: str) -> int:
        raise FuseOSError(errno.EROFS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ncmount",
        description="Mount a directory containing .nc archives as a read-only compressed folder.",
    )
    parser.add_argument("source_dir", type=Path, help="Source directory containing .nc archives")
    parser.add_argument("mountpoint", type=Path, help="Target FUSE mount directory")
    parser.add_argument(
        "-f",
        "--foreground",
        action="store_true",
        help="Run FUSE daemon in the foreground",
    )
    parser.add_argument(
        "--allow-other",
        action="store_true",
        help="Allow other users to access the mount (requires user_allow_other in /etc/fuse.conf)",
    )
    parser.add_argument(
        "--nothreads",
        action="store_true",
        help="Disable FUSE multithreading",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for neural codec decoding (default: auto)",
    )
    parser.add_argument(
        "--cache-mb",
        type=int,
        default=512,
        help="In-memory LRU WAV cache limit in MiB (default: 512)",
    )
    parser.add_argument(
        "--vfs-cache-size",
        type=int,
        default=32,
        help="Maximum number of parsed .nc index entries to cache (default: 32)",
    )
    parser.add_argument(
        "--idle-unload-sec",
        type=float,
        default=60.0,
        help="Unload neural codec models & VRAM after N idle seconds (0 disables; default: 60)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if FUSE is None:
        print(
            "Error: 'fusepy' is not installed.\n"
            "Please install it first:\n"
            "  pip install fusepy\n"
            "(System libfuse.so.2 is already required by fusepy.)",
            file=sys.stderr,
        )
        return 1

    source_dir = args.source_dir.resolve()
    mountpoint = args.mountpoint.resolve()

    if not source_dir.is_dir():
        print(f"Error: source_dir is not a directory: {source_dir}", file=sys.stderr)
        return 1
    if not mountpoint.is_dir():
        print(f"Error: mountpoint is not a directory: {mountpoint}", file=sys.stderr)
        return 1

    index_cache = NcIndexCache(max_entries=args.vfs_cache_size)
    router = VirtualRouter(source_dir, index_cache=index_cache)
    audio_manager = NcAudioCacheManager(
        device=args.device,
        max_cache_bytes=max(0, args.cache_mb) * 1024 * 1024,
        idle_unload_sec=args.idle_unload_sec,
    )
    fs = NcMountFS(source_dir=source_dir, router=router, audio_manager=audio_manager)

    fuse_kwargs: dict[str, Any] = {
        "nothreads": args.nothreads,
        "foreground": args.foreground,
        "ro": True,
    }
    if args.allow_other:
        fuse_kwargs["allow_other"] = True

    try:
        FUSE(fs, str(mountpoint), **fuse_kwargs)
    finally:
        audio_manager.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
