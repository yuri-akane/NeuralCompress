"""
NeuralCompress container packaging module (.nc files).
Supports multi-file (solid archive) packaging.

Design:
- Raw .nc contains uncompressed UTF-8 JSON metadata and raw int16 token chunks.
- When compressed (either in Python via lzma or externally via `xz -9e`), the entire
  .nc container (including metadata) is compressed into a standard XZ stream.
- unpack_nc automatically detects XZ magic bytes (b"\\xfd7zXZ\\x00") and decompresses
  transparently, allowing both uncompressed .nc and XZ-compressed .nc files.
"""

import json
import lzma
from pathlib import Path
import struct
from typing import Any, TYPE_CHECKING

import constants

if TYPE_CHECKING:
    import torch

MAGIC_HEADER = b"NCMP"  # Neural CoMPress magic bytes
XZ_MAGIC = b"\xfd7zXZ\x00"  # Standard XZ stream magic bytes
FORMAT_VERSION = 5

# Storage type constants
STORAGE_NEURAL = "neural"
STORAGE_OGG_PASSTHROUGH = "ogg_passthrough"
STORAGE_OGG_HYBRID = "ogg_hybrid"


def pack_nc(
    files_data: list[dict[str, Any]],
    codec_name: str,
    codec_params: dict[str, Any],
    bits_per_token: int,
    sample_rate: int,
    folder_name: str | None = None,
    text_files_data: list[dict[str, Any]] | None = None,
) -> bytes:
    """
    Pack audio token tensors, OGG passthrough bytes, optional text files,
    and metadata into a single uncompressed .nc binary payload.
    No LZMA compression is applied inside this function.
    
    Args:
        files_data: List of dicts, each containing:
            For neural-encoded entries (storage_type="neural" or absent):
                - 'filename': str
                - 'codes': torch.Tensor (discrete tokens)
                - 'original_sr': int
                - 'channels': int
                - 'original_samples': int
            For OGG passthrough entries (storage_type="ogg_passthrough"):
                - 'filename': str
                - 'ogg_data': bytes  (raw OGG Vorbis binary)
                - 'original_sr': int
                - 'channels': int
                - 'original_samples': int
        codec_name: str (e.g. 'snac', 'dac', 'encodec')
        codec_params: dict
        bits_per_token: int
        sample_rate: int (codec native sample rate)
        folder_name: Optional[str] (original folder name if compressed from a directory)
        text_files_data: Optional list of dicts, each containing:
            - 'filename': str
            - 'data': bytes
    """
    import torch

    files_metadata = []
    raw_tokens_chunks = bytearray()
    raw_ogg_chunks = bytearray()

    for item in files_data:
        storage_type = item.get("storage_type", STORAGE_NEURAL)

        if storage_type == STORAGE_OGG_HYBRID:
            ogg_data = item.get("ogg_data", b"")
            if isinstance(ogg_data, (bytearray, memoryview)):
                ogg_data = bytes(ogg_data)
            ogg_size = len(ogg_data)

            codes = item["codes"]
            shape = list(codes.shape)
            numel = int(codes.numel())
            original_samples = item.get("original_samples", 0)

            file_entry = {
                "filename": item.get("filename", "audio.wav"),
                "storage_type": STORAGE_OGG_HYBRID,
                "original_sr": item.get("original_sr", sample_rate),
                "channels": item.get("channels", shape[0] if len(shape) > 1 else 1),
                "original_samples": original_samples,
                "ogg_size": ogg_size,
                "tokens_shape": shape,
                "tokens_numel": numel,
            }
            for opt_key in (
                "zero_intervals",
                "ogg_segments",
                "neural_segments",
                "fade_ms",
                "crossfade_ms",
            ):
                if opt_key in item:
                    file_entry[opt_key] = item[opt_key]
            if original_samples == 0 or (ogg_size == 0 and numel == 0):
                file_entry["is_empty"] = True

            files_metadata.append(file_entry)
            raw_ogg_chunks.extend(ogg_data)
            if numel > 0:
                chunk_bytes = codes.to(torch.int16).cpu().numpy().tobytes()
                raw_tokens_chunks.extend(chunk_bytes)

        elif storage_type == STORAGE_OGG_PASSTHROUGH:
            ogg_data = item.get("ogg_data", b"")
            if isinstance(ogg_data, (bytearray, memoryview)):
                ogg_data = bytes(ogg_data)
            ogg_size = len(ogg_data)

            file_entry = {
                "filename": item.get("filename", "audio.wav"),
                "storage_type": STORAGE_OGG_PASSTHROUGH,
                "original_sr": item.get("original_sr", sample_rate),
                "channels": item.get("channels", 1),
                "original_samples": item.get("original_samples", 0),
                "ogg_size": ogg_size,
            }
            has_gate = "zero_intervals" in item or "active_segments" in item
            if item.get("original_samples", 0) == 0 or (ogg_size == 0 and not has_gate):
                file_entry["is_empty"] = True
            if "zero_intervals" in item:
                file_entry["zero_intervals"] = item["zero_intervals"]
            if "active_segments" in item:
                file_entry["active_segments"] = item["active_segments"]
            if "fade_ms" in item:
                file_entry["fade_ms"] = item["fade_ms"]
            files_metadata.append(file_entry)
            raw_ogg_chunks.extend(ogg_data)

        else:
            # Neural storage (default)
            codes = item["codes"]
            shape = list(codes.shape)
            numel = int(codes.numel())

            original_samples = item.get("original_samples", 0)
            file_entry = {
                "filename": item.get("filename", "audio.wav"),
                "storage_type": STORAGE_NEURAL,
                "original_sr": item.get("original_sr", sample_rate),
                "channels": item.get("channels", shape[0] if len(shape) > 1 else 1),
                "original_samples": original_samples,
                "tokens_shape": shape,
                "tokens_numel": numel,
            }
            has_gate = "zero_intervals" in item or "active_segments" in item
            if original_samples == 0 or (numel == 0 and not has_gate):
                file_entry["is_empty"] = True
            if "zero_intervals" in item:
                file_entry["zero_intervals"] = item["zero_intervals"]
            if "active_segments" in item:
                file_entry["active_segments"] = item["active_segments"]
            if "fade_ms" in item:
                file_entry["fade_ms"] = item["fade_ms"]
            files_metadata.append(file_entry)

            # Append int16 raw bytes directly without compression
            chunk_bytes = codes.to(torch.int16).cpu().numpy().tobytes()
            raw_tokens_chunks.extend(chunk_bytes)

    # Process text files if any
    text_files_metadata = []
    raw_text_chunks = bytearray()
    if text_files_data:
        for t_item in text_files_data:
            t_data = t_item["data"]
            if isinstance(t_data, str):
                t_data = t_data.encode("utf-8")
            text_files_metadata.append({
                "filename": t_item.get("filename", "unknown.txt"),
                "size": len(t_data),
            })
            raw_text_chunks.extend(t_data)

    metadata = {
        "format_version": FORMAT_VERSION,
        "codec_name": codec_name,
        "codec_params": codec_params,
        "bits_per_token": bits_per_token,
        "sample_rate": sample_rate,
        "files": files_metadata,
    }
    if text_files_metadata:
        metadata["text_files"] = text_files_metadata
    if folder_name:
        metadata["folder_name"] = str(folder_name)

    meta_json = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    meta_len = len(meta_json)

    packed_data = bytearray()
    packed_data.extend(MAGIC_HEADER)
    packed_data.extend(struct.pack("<B", FORMAT_VERSION))
    packed_data.extend(struct.pack("<I", meta_len))
    packed_data.extend(meta_json)
    packed_data.extend(raw_tokens_chunks)
    packed_data.extend(raw_text_chunks)
    packed_data.extend(raw_ogg_chunks)

    return bytes(packed_data)


def unpack_nc(data: bytes) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Unpack .nc binary payload.
    Supports both raw .nc and transparently decompresses XZ-compressed .nc payloads.
    Supports FORMAT_VERSION 4 (neural only) and 5+ (neural + ogg_passthrough).

    Returns:
        (unpacked_audio_files, unpacked_text_files, container_metadata)
        unpacked_audio_files: list of dicts, one per audio file.
            For neural entries (storage_type="neural"):
                {
                    'filename': str,
                    'storage_type': 'neural',
                    'codes': torch.Tensor,
                    'original_sr': int,
                    'channels': int,
                    'original_samples': int,
                    'tokens_shape': list,
                    ...
                }
            For OGG passthrough entries (storage_type="ogg_passthrough"):
                {
                    'filename': str,
                    'storage_type': 'ogg_passthrough',
                    'ogg_data': bytes,
                    'original_sr': int,
                    'channels': int,
                    'original_samples': int,
                }
        unpacked_text_files: list of dicts:
            [{'filename': str, 'data': bytes}, ...]
        container_metadata: dict
    """
    import torch

    # Check if the entire payload is compressed with XZ/LZMA
    if data.startswith(XZ_MAGIC):
        data = lzma.decompress(data)

    if len(data) < 9:
        raise ValueError("Invalid .nc file: file too short.")

    magic = data[:4]
    if magic != MAGIC_HEADER:
        raise ValueError(f"Invalid file format: expected header {MAGIC_HEADER}, got {magic}")

    version = struct.unpack("<B", data[4:5])[0]
    meta_len = struct.unpack("<I", data[5:9])[0]

    meta_end = 9 + meta_len
    if len(data) < meta_end:
        raise ValueError("Corrupt file: header length exceeds file size.")

    meta_json = data[9:meta_end].decode("utf-8")
    metadata = json.loads(meta_json)

    raw_payload_bytes = data[meta_end:]
    audio_files_meta = metadata.get("files", [])

    # ---- 1. Build neural token section ----
    # Neural and hybrid entries contribute tokens_numel; pure OGG entries have none.
    total_tokens_elements = sum(
        f.get("tokens_numel", 0)
        for f in audio_files_meta
        if f.get("storage_type", STORAGE_NEURAL) in (STORAGE_NEURAL, STORAGE_OGG_HYBRID)
    )
    total_tokens_bytes = total_tokens_elements * 2  # int16 = 2 bytes

    tokens_bytes = raw_payload_bytes[:total_tokens_bytes]
    all_tokens_tensor = (
        torch.frombuffer(bytearray(tokens_bytes), dtype=torch.int16)
        if total_tokens_elements > 0
        else torch.empty(0, dtype=torch.int16)
    )

    # ---- 2. Text section ----
    total_text_bytes = sum(t.get("size", 0) for t in metadata.get("text_files", []))
    text_section_start = total_tokens_bytes
    text_section_end = text_section_start + total_text_bytes
    raw_text_bytes = raw_payload_bytes[text_section_start:text_section_end]

    # ---- 3. OGG passthrough section (v5+) ----
    raw_ogg_bytes = raw_payload_bytes[text_section_end:]

    # Pre-compute per-entry OGG byte offsets in declaration order
    ogg_byte_offsets: dict[int, int] = {}
    _ogg_cursor = 0
    for idx, fm in enumerate(audio_files_meta):
        if fm.get("storage_type") in (STORAGE_OGG_PASSTHROUGH, STORAGE_OGG_HYBRID):
            ogg_byte_offsets[idx] = _ogg_cursor
            _ogg_cursor += fm.get("ogg_size", 0)

    # ---- Reconstruct file list in original order ----
    unpacked_audio_files: list[dict[str, Any]] = []
    neural_offset_elements = 0

    for idx, file_meta in enumerate(audio_files_meta):
        st = file_meta.get("storage_type", STORAGE_NEURAL)
        filename = file_meta.get("filename", "audio.wav")
        original_sr = file_meta.get("original_sr", metadata.get("sample_rate", 24000))
        channels = file_meta.get("channels", 1)
        original_samples = file_meta.get("original_samples", 0)

        if st == STORAGE_OGG_HYBRID:
            ogg_size = file_meta.get("ogg_size", 0)
            byte_start = ogg_byte_offsets[idx]
            ogg_data = bytes(raw_ogg_bytes[byte_start : byte_start + ogg_size])

            numel = file_meta.get("tokens_numel", 0)
            shape = file_meta.get("tokens_shape", [1, 0, 0])
            if numel == 0:
                codes = torch.empty(shape, dtype=torch.int16)
            else:
                slice_tensor = all_tokens_tensor[
                    neural_offset_elements : neural_offset_elements + numel
                ].clone()
                codes = slice_tensor.reshape(shape)
            neural_offset_elements += numel

            unpacked_entry: dict[str, Any] = {
                "filename": filename,
                "storage_type": STORAGE_OGG_HYBRID,
                "ogg_data": ogg_data,
                "codes": codes,
                "original_sr": original_sr,
                "channels": channels,
                "original_samples": original_samples,
                "tokens_shape": shape,
                "is_empty": file_meta.get("is_empty", ogg_size == 0 and numel == 0),
            }
            for opt_key in (
                "zero_intervals",
                "ogg_segments",
                "neural_segments",
                "fade_ms",
                "crossfade_ms",
            ):
                if opt_key in file_meta:
                    unpacked_entry[opt_key] = file_meta[opt_key]
            unpacked_audio_files.append(unpacked_entry)

        elif st == STORAGE_OGG_PASSTHROUGH:
            ogg_size = file_meta.get("ogg_size", 0)
            byte_start = ogg_byte_offsets[idx]
            ogg_data = bytes(raw_ogg_bytes[byte_start : byte_start + ogg_size])
            unpacked_entry: dict[str, Any] = {
                "filename": filename,
                "storage_type": STORAGE_OGG_PASSTHROUGH,
                "ogg_data": ogg_data,
                "original_sr": original_sr,
                "channels": channels,
                "original_samples": original_samples,
                "is_empty": file_meta.get("is_empty", ogg_size == 0),
            }
            if "zero_intervals" in file_meta:
                unpacked_entry["zero_intervals"] = file_meta["zero_intervals"]
            if "active_segments" in file_meta:
                unpacked_entry["active_segments"] = file_meta["active_segments"]
            if "fade_ms" in file_meta:
                unpacked_entry["fade_ms"] = file_meta["fade_ms"]
            unpacked_audio_files.append(unpacked_entry)

        else:
            # Neural entry
            numel = file_meta.get("tokens_numel", 0)
            shape = file_meta.get("tokens_shape", [1, 0, 0])
            if numel == 0:
                codes = torch.empty(shape, dtype=torch.int16)
            else:
                slice_tensor = all_tokens_tensor[
                    neural_offset_elements : neural_offset_elements + numel
                ].clone()
                codes = slice_tensor.reshape(shape)
            neural_offset_elements += numel

            unpacked_entry: dict[str, Any] = {
                "filename": filename,
                "storage_type": STORAGE_NEURAL,
                "codes": codes,
                "original_sr": original_sr,
                "channels": channels,
                "original_samples": original_samples,
                "tokens_shape": shape,
                "is_empty": file_meta.get("is_empty", numel == 0),
            }
            if "zero_intervals" in file_meta:
                unpacked_entry["zero_intervals"] = file_meta["zero_intervals"]
            if "active_segments" in file_meta:
                unpacked_entry["active_segments"] = file_meta["active_segments"]
            if "fade_ms" in file_meta:
                unpacked_entry["fade_ms"] = file_meta["fade_ms"]
            unpacked_audio_files.append(unpacked_entry)

    # Unpack text files if any
    unpacked_text_files: list[dict[str, Any]] = []
    text_files_meta = metadata.get("text_files", [])
    text_offset = 0
    for t_meta in text_files_meta:
        sz = t_meta["size"]
        t_data = raw_text_bytes[text_offset : text_offset + sz]
        text_offset += sz
        unpacked_text_files.append({
            "filename": t_meta.get("filename", "unknown.txt"),
            "data": bytes(t_data),
        })

    return unpacked_audio_files, unpacked_text_files, metadata


def create_nc_payload(
    compress: bool | None = None,
    preset: int | None = None,
    **kwargs,
) -> bytes:
    """
    Pack metadata, audio tokens, and text into .nc payload, optionally compressing with LZMA (XZ).
    """
    data = pack_nc(**kwargs)
    should_compress = compress if compress is not None else constants.compress_nc
    if should_compress:
        lzma_preset = preset if preset is not None else constants.lzma_preset
        data = lzma.compress(data, preset=lzma_preset)
    return data


def save_nc_archive(
    filepath: Path | str,
    compress: bool | None = None,
    preset: int | None = None,
    **kwargs,
) -> int:
    """
    Pack and write archive to disk.
    
    Args:
        filepath: Destination path (.nc).
        compress: Whether to compress the whole container with LZMA (XZ).
                  Defaults to constants.compress_nc.
        preset: LZMA compression preset (0-9). Defaults to constants.lzma_preset.
        **kwargs: Arguments passed to pack_nc().
    """
    data = create_nc_payload(compress=compress, preset=preset, **kwargs)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def load_nc_archive(filepath: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read archive from disk and unpack (handles both raw and XZ-compressed .nc)."""
    path = Path(filepath)
    with open(path, "rb") as f:
        data = f.read()
    return unpack_nc(data)
