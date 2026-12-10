#!/usr/bin/env python3
"""
Neural Audio Codec Compression Benchmark & Audio Reconstruction Tool.
Main entry point for running compression and quality evaluations.
Integrates with .nc containers for realistic, fully decodable compression benchmarks.
"""

import csv
from pathlib import Path
import sys
import time

from neural_codecs import CODEC_REGISTRY, create_codec, get_available_codecs, normalize_codecs
from config import AppConfig, load_config
from audio_decoder import collect_audio_files, collect_text_files, load_audio_file, save_audio_file
from container import create_nc_payload, STORAGE_NEURAL, STORAGE_OGG_HYBRID, STORAGE_OGG_PASSTHROUGH
from encode_filters import decode_with_filters, encode_with_filters
from ogg_passthrough import (
    select_passthrough_files,
    encode_ogg_with_filters,
    decode_ogg_with_filters,
    prepare_hybrid_passthrough_plan,
    encode_hybrid_with_plan,
    decode_ogg_hybrid,
)


def run_benchmark(
    config: AppConfig | None = None,
    input_dir_override: str | None = None,
    output_csv_override: str | None = None,
    codecs_override: list[str] | None = None,
    reconstruct_override: bool | None = None,
    save_nc_override: bool | None = None,
    force_mono_override: bool | None = None,
    encodec_bw_override: float | None = None,
    dac_nq_override: int | None = None,
    snac_model_override: str | None = None,
):
    try:
        import torch
        from metrics import calculate_compression_metrics, calculate_reconstruction_metrics
    except ImportError as e:
        print(f"Error: Missing required library ({e}). Please install requirements: pip install torch torchaudio soundfile")
        sys.exit(1)

    if config is None:
        config = load_config()

    # Resolve settings (CLI overrides defaults from constants.py)
    gen = config.general
    input_dir = input_dir_override or gen.input_dir
    output_csv = output_csv_override or gen.output_csv
    raw_codecs = codecs_override if codecs_override is not None else gen.enabled_codecs
    selected_codecs = normalize_codecs(raw_codecs)
    reconstruct = reconstruct_override if reconstruct_override is not None else gen.reconstruct
    save_nc = save_nc_override if save_nc_override is not None else getattr(gen, "save_nc", True)
    force_mono = force_mono_override if force_mono_override is not None else gen.force_mono

    # Codec parameters
    encodec_params = dict(config.get_codec_params("encodec"))
    if encodec_bw_override is not None:
        encodec_params["bandwidth"] = encodec_bw_override

    dac_params = dict(config.get_codec_params("dac"))
    if dac_nq_override is not None:
        dac_params["n_quantizers"] = dac_nq_override

    snac_params = dict(config.get_codec_params("snac"))
    if snac_model_override is not None:
        snac_params["model_type"] = snac_model_override

    codec_params_map = {
        "encodec": encodec_params,
        "dac": dac_params,
        "snac": snac_params,
    }

    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"Error: Input path '{input_dir}' not found.")
        sys.exit(1)

    if input_path.is_file():
        audio_files = [input_path]
        text_files = []
        folder_name = None
    else:
        audio_files = collect_audio_files(input_path)
        text_files = collect_text_files(input_path)
        folder_name = input_path.name

    if not audio_files and not text_files:
        print(f"No supported audio or text files found in '{input_dir}'.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    total_files_msg = f"{len(audio_files)} audio file(s)"
    if text_files:
        total_files_msg += f", {len(text_files)} text file(s)"
    print(f"Input path: {input_path.resolve()} ({total_files_msg})")
    print(f"Target codecs: {', '.join(selected_codecs)}")
    print(
        f"Settings: EnCodec={encodec_params.get('bandwidth', 24.0)}kbps, "
        f"DAC={dac_params.get('n_quantizers', 9)} quantizers, "
        f"SNAC={snac_params.get('model_type', '44khz')} model"
    )
    compress_status = f"LZMA preset {config.container.lzma_preset}" if config.container.compress_nc else "Raw (Uncompressed)"
    print(f"Container Compression: .nc ({compress_status})")
    pt_cfg = config.ogg_passthrough
    print(f"OGG Passthrough: mode={pt_cfg.mode}, percent={pt_cfg.percent}%, max_sec={pt_cfg.sec}s, quality={pt_cfg.quality}, tail_neural_sec={pt_cfg.tail_neural_sec}s, crossfade_ms={pt_cfg.crossfade_ms}ms")
    print(f"Audio Channels Mode: {'Forced Mono' if force_mono else 'Stereo / Passthrough (Dual-Mono per-channel encode)'}")
    print(f"Compressed Binary (.nc) Output: {'Enabled' if save_nc else 'Disabled'}")
    print(f"Reconstructed Audio Output: {'Enabled' if reconstruct else 'Disabled'}\n")

    reconstruct_dir = Path(gen.reconstructed_dir)
    if reconstruct:
        reconstruct_dir.mkdir(parents=True, exist_ok=True)

    compressed_dir = Path(gen.compressed_dir)
    if save_nc:
        compressed_dir.mkdir(parents=True, exist_ok=True)

    # Instantiate compressors
    compressors = []
    for c_name in selected_codecs:
        c_name_lower = c_name.lower()
        if c_name_lower in CODEC_REGISTRY:
            params = codec_params_map.get(c_name_lower, config.get_codec_params(c_name_lower))
            print(f"Loading {c_name} model with params: {params}...")
            comp = create_codec(c_name_lower, device=device, **params)
            comp.codec_id = c_name_lower
            compressors.append(comp)
        else:
            print(f"Warning: Codec '{c_name}' is not registered. Skipping.")

    if not compressors:
        print("No valid codecs selected. Exiting.")
        return

    passthrough_paths, neural_paths = select_passthrough_files(
        audio_files, pt_cfg.mode, pt_cfg.percent, max_sec=pt_cfg.sec
    )
    if pt_cfg.mode != "none" and passthrough_paths:
        print(f"Selected {len(passthrough_paths)} file(s) for OGG passthrough, {len(neural_paths)} file(s) for neural codecs.")

    print("\n" + "=" * 114)
    print(
        f"{'Filename':<22} | {'Codec':<14} | {'Orig Size':<10} | {'NC Size':<10} | "
        f"{'Ratio':<7} | {'Bitrate':<9} | {'MeanDiff':<9} | {'SNR':<8}"
    )
    print("=" * 114)

    summary_records = []
    codec_encoded_files = {comp.name: [] for comp in compressors}

    for audio_file in audio_files:
        orig_size = audio_file.stat().st_size
        try:
            waveform, sr = load_audio_file(audio_file)
        except Exception as e:
            print(f"Warning: Skipping '{audio_file.name}': {e}")
            continue
        duration = waveform.shape[-1] / sr if sr > 0 else 0.0
        is_passthrough = audio_file in passthrough_paths

        # Determine relative path and subdirectory if nested
        rel_path = (
            audio_file.relative_to(input_path)
            if input_path.is_dir() and audio_file.is_relative_to(input_path)
            else Path(audio_file.name)
        )
        rel_subdir = rel_path.parent

        if is_passthrough:
            work_wav = waveform.mean(dim=0, keepdim=True) if (force_mono and waveform.shape[0] > 1) else waveform
            t0_plan = time.time()
            plan = prepare_hybrid_passthrough_plan(work_wav, sr, config=config)
            plan_time = time.time() - t0_plan

            if plan["mode"] in ("empty", "ogg_only"):
                ogg_bytes = plan.get("ogg_data", b"")
                t0_dec = time.time()
                if work_wav.shape[-1] == 0:
                    rec_ogg_wav = torch.zeros((work_wav.shape[0], 0), dtype=torch.float32)
                else:
                    rec_ogg_wav, _ = decode_ogg_with_filters(
                        ogg_data=ogg_bytes,
                        original_samples=work_wav.shape[-1],
                        original_sr=sr,
                        channels=work_wav.shape[0],
                        zero_intervals=plan.get("zero_intervals"),
                        active_segments=plan.get("active_segments"),
                    )
                pt_encode_time = plan_time
                pt_rec_metrics = calculate_reconstruction_metrics(work_wav, rec_ogg_wav)

                for comp in compressors:
                    file_meta = {
                        "filename": audio_file.name,
                        "storage_type": STORAGE_OGG_PASSTHROUGH,
                        "ogg_data": ogg_bytes,
                        "original_sr": sr,
                        "channels": work_wav.shape[0],
                        "original_samples": work_wav.shape[-1],
                    }
                    if "zero_intervals" in plan:
                        file_meta["zero_intervals"] = plan["zero_intervals"]
                        file_meta["active_segments"] = plan["active_segments"]
                        file_meta["fade_ms"] = plan.get("fade_ms", 0.0)
                    codec_encoded_files[comp.name].append({
                        **file_meta,
                        "filename": rel_path.as_posix(),
                    })

                    codec_id = getattr(comp, "codec_id", comp.name.lower().split("_")[0])
                    codec_p = codec_params_map.get(codec_id, config.get_codec_params(codec_id))
                    nc_payload = create_nc_payload(
                        files_data=[file_meta],
                        codec_name=codec_id,
                        codec_params=codec_p,
                        bits_per_token=comp.bits_per_token(),
                        sample_rate=comp.target_sample_rate(),
                        compress=config.container.compress_nc,
                        preset=config.container.lzma_preset,
                    )

                    metrics = calculate_compression_metrics(
                        codes=[],
                        bits_per_token=0,
                        original_size_bytes=orig_size,
                        duration_sec=duration,
                        compressed_size_bytes=len(nc_payload),
                    )

                    compressed_file_str = "None"
                    if save_nc:
                        sub_comp_dir = compressed_dir / rel_subdir
                        sub_comp_dir.mkdir(parents=True, exist_ok=True)
                        comp_file_path = sub_comp_dir / f"{audio_file.stem}_{comp.name}.nc"
                        with open(comp_file_path, "wb") as f_nc:
                            f_nc.write(nc_payload)
                        compressed_file_str = comp_file_path.name

                    reconstruct_file_str = "None"
                    if reconstruct:
                        sub_rec_dir = reconstruct_dir / rel_subdir
                        sub_rec_dir.mkdir(parents=True, exist_ok=True)
                        rec_path = sub_rec_dir / f"{audio_file.stem}_{comp.name}.ogg"
                        if len(ogg_bytes) > 0:
                            rec_path.write_bytes(ogg_bytes)
                        else:
                            save_audio_file(rec_path, rec_ogg_wav, sr)
                        reconstruct_file_str = rec_path.name

                    mean_diff_str = f"{pt_rec_metrics['mean_abs_diff']:.6f}" if pt_rec_metrics["mean_abs_diff"] is not None else "N/A"
                    snr_str = f"{pt_rec_metrics['snr_db']:>5.2f}dB" if pt_rec_metrics["snr_db"] is not None else "N/A"
                    codec_label = f"{comp.name[:8]}(OGG)"
                    print(
                        f"{audio_file.name[:20]:<22} | "
                        f"{codec_label:<14} | "
                        f"{orig_size / 1024:<8.1f}KB | "
                        f"{metrics['packed_bytes'] / 1024:<8.1f}KB | "
                        f"{metrics['ratio_pct']:>6.2f}% | "
                        f"{metrics['packed_kbps']:>6.1f}kbps | "
                        f"{mean_diff_str:<9} | "
                        f"{snr_str:<8}"
                    )

                    summary_records.append({
                        "filename": audio_file.name,
                        "storage_type": STORAGE_OGG_PASSTHROUGH,
                        "duration_sec": round(duration, 2),
                        "original_bytes": orig_size,
                        "codec": comp.name,
                        "tokens": metrics["tokens"],
                        "theoretical_bytes": metrics["theoretical_bytes"],
                        "theoretical_kbps": metrics["theoretical_kbps"],
                        "nc_packed_bytes": metrics["packed_bytes"],
                        "nc_packed_kbps": metrics["packed_kbps"],
                        "compression_ratio_pct": metrics["ratio_pct"],
                        "size_reduction_pct": metrics["savings_pct"],
                        "mean_abs_diff": pt_rec_metrics["mean_abs_diff"],
                        "snr_db": pt_rec_metrics["snr_db"],
                        "encode_time_sec": round(pt_encode_time, 2),
                        "compressed_nc_file": compressed_file_str,
                        "reconstructed_wav": reconstruct_file_str,
                    })
                continue

            # Hybrid or Neural-only (from passthrough tail)
            for comp in compressors:
                t0 = time.time()
                pt_res = encode_hybrid_with_plan(plan, comp, sr, chunk_sec=config.general.chunk_sec)
                encode_time = plan_time + (time.time() - t0)
                st = pt_res["storage_type"]
                codes = pt_res["codes"]

                file_meta = {
                    "filename": audio_file.name,
                    "original_sr": sr,
                    "original_samples": work_wav.shape[-1],
                    **pt_res,
                }
                codec_encoded_files[comp.name].append({
                    **file_meta,
                    "filename": rel_path.as_posix(),
                })

                codec_id = getattr(comp, "codec_id", comp.name.lower().split("_")[0])
                codec_p = codec_params_map.get(codec_id, config.get_codec_params(codec_id))
                nc_payload = create_nc_payload(
                    files_data=[file_meta],
                    codec_name=codec_id,
                    codec_params=codec_p,
                    bits_per_token=comp.bits_per_token(),
                    sample_rate=comp.target_sample_rate(),
                    compress=config.container.compress_nc,
                    preset=config.container.lzma_preset,
                )

                metrics = calculate_compression_metrics(
                    codes=codes,
                    bits_per_token=comp.bits_per_token(),
                    original_size_bytes=orig_size,
                    duration_sec=duration,
                    compressed_size_bytes=len(nc_payload),
                )

                compressed_file_str = "None"
                if save_nc:
                    sub_comp_dir = compressed_dir / rel_subdir
                    sub_comp_dir.mkdir(parents=True, exist_ok=True)
                    comp_file_path = sub_comp_dir / f"{audio_file.stem}_{comp.name}.nc"
                    with open(comp_file_path, "wb") as f_nc:
                        f_nc.write(nc_payload)
                    compressed_file_str = comp_file_path.name

                if st == STORAGE_OGG_HYBRID:
                    rec_wav, rec_sr = decode_ogg_hybrid(
                        ogg_data=pt_res["ogg_data"],
                        codes=codes,
                        compressor=comp,
                        original_samples=work_wav.shape[-1],
                        original_sr=sr,
                        channels=work_wav.shape[0],
                        chunk_frames=config.general.chunk_frames,
                        overlap_frames=config.general.overlap_frames,
                        ogg_segments=pt_res.get("ogg_segments"),
                        neural_segments=pt_res.get("neural_segments"),
                        zero_intervals=pt_res.get("zero_intervals"),
                        fade_ms=pt_res.get("fade_ms", 0.0),
                    )
                    rec_metrics = calculate_reconstruction_metrics(work_wav, rec_wav)
                    codec_label = f"{comp.name[:8]}(HYB)"
                else:
                    rec_wav = decode_with_filters(
                        compressor=comp,
                        codes=codes,
                        original_samples=work_wav.shape[-1],
                        original_sr=sr,
                        chunk_frames=config.general.chunk_frames,
                        overlap_frames=config.general.overlap_frames,
                        zero_intervals=pt_res.get("zero_intervals"),
                        active_segments=pt_res.get("active_segments"),
                        fade_ms=pt_res.get("fade_ms", 0.0),
                    )
                    rec_sr = comp.target_sample_rate()
                    ref_wav = comp.prepare_audio(waveform, sr, mono=force_mono)
                    rec_metrics = calculate_reconstruction_metrics(ref_wav, rec_wav)
                    del ref_wav
                    codec_label = comp.name

                reconstruct_file_str = "None"
                if reconstruct:
                    sub_rec_dir = reconstruct_dir / rel_subdir
                    sub_rec_dir.mkdir(parents=True, exist_ok=True)
                    rec_path = sub_rec_dir / f"{audio_file.stem}_{comp.name}.ogg"
                    save_audio_file(rec_path, rec_wav, rec_sr)
                    reconstruct_file_str = rec_path.name
                del rec_wav

                mean_diff_str = f"{rec_metrics['mean_abs_diff']:.6f}" if rec_metrics["mean_abs_diff"] is not None else "N/A"
                snr_str = f"{rec_metrics['snr_db']:>5.2f}dB" if rec_metrics["snr_db"] is not None else "N/A"
                print(
                    f"{audio_file.name[:20]:<22} | "
                    f"{codec_label:<14} | "
                    f"{orig_size / 1024:<8.1f}KB | "
                    f"{metrics['packed_bytes'] / 1024:<8.1f}KB | "
                    f"{metrics['ratio_pct']:>6.2f}% | "
                    f"{metrics['packed_kbps']:>6.1f}kbps | "
                    f"{mean_diff_str:<9} | "
                    f"{snr_str:<8}"
                )

                summary_records.append({
                    "filename": audio_file.name,
                    "storage_type": st,
                    "duration_sec": round(duration, 2),
                    "original_bytes": orig_size,
                    "codec": comp.name,
                    "tokens": metrics["tokens"],
                    "theoretical_bytes": metrics["theoretical_bytes"],
                    "theoretical_kbps": metrics["theoretical_kbps"],
                    "nc_packed_bytes": metrics["packed_bytes"],
                    "nc_packed_kbps": metrics["packed_kbps"],
                    "compression_ratio_pct": metrics["ratio_pct"],
                    "size_reduction_pct": metrics["savings_pct"],
                    "mean_abs_diff": rec_metrics["mean_abs_diff"],
                    "snr_db": rec_metrics["snr_db"],
                    "encode_time_sec": round(encode_time, 2),
                    "compressed_nc_file": compressed_file_str,
                    "reconstructed_wav": reconstruct_file_str,
                })
            continue

        for comp in compressors:
            t0 = time.time()
            encode_res = encode_with_filters(
                compressor=comp,
                waveform=waveform,
                orig_sr=sr,
                chunk_sec=config.general.chunk_sec,
                mono=force_mono,
                config=config,
            )
            encode_time = time.time() - t0
            codes = encode_res["codes"]

            # Prepare metadata for single file container
            file_meta = {
                "filename": audio_file.name,
                "original_sr": sr,
                "original_samples": waveform.shape[-1],
                **encode_res,
            }
            # Solid archive stores relative path (including subfolders) so decode restores directory structure
            codec_encoded_files[comp.name].append({
                **file_meta,
                "filename": rel_path.as_posix(),
            })

            codec_id = getattr(comp, "codec_id", comp.name.lower().split("_")[0])
            codec_p = codec_params_map.get(codec_id, config.get_codec_params(codec_id))
            nc_payload = create_nc_payload(
                files_data=[file_meta],
                codec_name=codec_id,
                codec_params=codec_p,
                bits_per_token=comp.bits_per_token(),
                sample_rate=comp.target_sample_rate(),
                compress=config.container.compress_nc,
                preset=config.container.lzma_preset,
            )

            metrics = calculate_compression_metrics(
                codes=codes,
                bits_per_token=comp.bits_per_token(),
                original_size_bytes=orig_size,
                duration_sec=duration,
                compressed_size_bytes=len(nc_payload),
            )

            # Save decodable compressed .nc container
            compressed_file_str = "None"
            if save_nc:
                sub_comp_dir = compressed_dir / rel_subdir
                sub_comp_dir.mkdir(parents=True, exist_ok=True)
                comp_file_path = sub_comp_dir / f"{audio_file.stem}_{comp.name}.nc"
                with open(comp_file_path, "wb") as f_nc:
                    f_nc.write(nc_payload)
                compressed_file_str = comp_file_path.name

            # Decode / Reconstruct to audio for fidelity evaluation (and optional saving)
            rec_wav = decode_with_filters(
                compressor=comp,
                codes=codes,
                original_samples=waveform.shape[-1],
                original_sr=sr,
                chunk_frames=config.general.chunk_frames,
                overlap_frames=config.general.overlap_frames,
                zero_intervals=encode_res.get("zero_intervals"),
                active_segments=encode_res.get("active_segments"),
                fade_ms=encode_res.get("fade_ms", 0.0),
            )  # [channels, samples]
            ref_wav = comp.prepare_audio(waveform, sr, mono=force_mono)
            rec_metrics = calculate_reconstruction_metrics(ref_wav, rec_wav)
            del ref_wav

            reconstruct_file_str = "None"
            if reconstruct:
                sub_rec_dir = reconstruct_dir / rel_subdir
                sub_rec_dir.mkdir(parents=True, exist_ok=True)
                rec_path = sub_rec_dir / f"{audio_file.stem}_{comp.name}.ogg"
                save_audio_file(rec_path, rec_wav, comp.target_sample_rate())
                reconstruct_file_str = rec_path.name
            del rec_wav

            mean_diff_str = f"{rec_metrics['mean_abs_diff']:.6f}" if rec_metrics["mean_abs_diff"] is not None else "N/A"
            snr_str = f"{rec_metrics['snr_db']:>5.2f}dB" if rec_metrics["snr_db"] is not None else "N/A"
            print(
                f"{audio_file.name[:20]:<22} | "
                f"{comp.name:<14} | "
                f"{orig_size / 1024:<8.1f}KB | "
                f"{metrics['packed_bytes'] / 1024:<8.1f}KB | "
                f"{metrics['ratio_pct']:>6.2f}% | "
                f"{metrics['packed_kbps']:>6.1f}kbps | "
                f"{mean_diff_str:<9} | "
                f"{snr_str:<8}"
            )

            summary_records.append({
                "filename": audio_file.name,
                "storage_type": STORAGE_NEURAL,
                "duration_sec": round(duration, 2),
                "original_bytes": orig_size,
                "codec": comp.name,
                "tokens": metrics["tokens"],
                "theoretical_bytes": metrics["theoretical_bytes"],
                "theoretical_kbps": metrics["theoretical_kbps"],
                "nc_packed_bytes": metrics["packed_bytes"],
                "nc_packed_kbps": metrics["packed_kbps"],
                "compression_ratio_pct": metrics["ratio_pct"],
                "size_reduction_pct": metrics["savings_pct"],
                "mean_abs_diff": rec_metrics["mean_abs_diff"],
                "snr_db": rec_metrics["snr_db"],
                "encode_time_sec": round(encode_time, 2),
                "compressed_nc_file": compressed_file_str,
                "reconstructed_wav": reconstruct_file_str,
            })

    print("=" * 114)

    # Multi-file Folder Solid Archive Summary
    if len(audio_files) > 1 or text_files:
        # Load text files if present (BMS/bmson charts etc.)
        text_files_data = []
        total_text_size = 0
        for t_file in text_files:
            t_data = t_file.read_bytes()
            t_size = len(t_data)
            total_text_size += t_size
            rel_path = t_file.relative_to(input_path) if input_path.is_dir() else Path(t_file.name)
            text_files_data.append({
                "filename": rel_path.as_posix(),
                "data": t_data,
            })

        total_audio_size = sum(f.stat().st_size for f in audio_files)
        total_orig = total_audio_size + total_text_size

        archive_label = input_path.name if input_path.is_dir() else input_path.stem
        info_str = f"{len(audio_files)} audio file(s)"
        if text_files:
            info_str += f", {len(text_files)} text file(s)"
        print("\n" + "=" * 114)
        print(f"Folder Solid Archive Summary: '{archive_label}' ({info_str}, Total Orig: {total_orig / 1024:.1f} KB)")
        print(
            f"{'Codec':<14} | {'Orig Total':<12} | {'Solid .nc':<12} | {'Solid Ratio':<12} | "
            f"{'Separate .nc Sum':<21} | {'Avg MeanDiff':<12} | {'Avg SNR':<8}"
        )
        print("-" * 114)

        for comp in compressors:
            codec_id = getattr(comp, "codec_id", comp.name.lower().split("_")[0])
            codec_p = codec_params_map.get(codec_id, config.get_codec_params(codec_id))
            solid_nc_payload = create_nc_payload(
                files_data=codec_encoded_files[comp.name],
                codec_name=codec_id,
                codec_params=codec_p,
                bits_per_token=comp.bits_per_token(),
                sample_rate=comp.target_sample_rate(),
                folder_name=folder_name,
                text_files_data=text_files_data if text_files_data else None,
                compress=config.container.compress_nc,
                preset=config.container.lzma_preset,
            )
            solid_size = len(solid_nc_payload)
            solid_ratio = (solid_size / total_orig * 100) if total_orig > 0 else 0
            separate_sum = sum(
                r["nc_packed_bytes"] for r in summary_records if r["codec"] == comp.name
            )
            separate_ratio = (separate_sum / total_orig * 100) if total_orig > 0 else 0

            diff_vals = [
                r["mean_abs_diff"]
                for r in summary_records
                if r["codec"] == comp.name and r["mean_abs_diff"] is not None
            ]
            snr_vals = [
                r["snr_db"]
                for r in summary_records
                if r["codec"] == comp.name and r["snr_db"] is not None
            ]
            avg_diff_str = f"{sum(diff_vals) / len(diff_vals):.6f}" if diff_vals else "N/A"
            avg_snr_str = f"{sum(snr_vals) / len(snr_vals):.2f}dB" if snr_vals else "N/A"

            print(
                f"{comp.name:<14} | "
                f"{total_orig / 1024:<10.1f}KB | "
                f"{solid_size / 1024:<10.1f}KB | "
                f"{solid_ratio:>10.2f}% | "
                f"{separate_sum / 1024:<10.1f}KB ({separate_ratio:>5.2f}%) | "
                f"{avg_diff_str:<12} | "
                f"{avg_snr_str:<8}"
            )

            if save_nc:
                solid_archive_path = compressed_dir / f"{archive_label}_{comp.name}.nc"
                with open(solid_archive_path, "wb") as f_nc:
                    f_nc.write(solid_nc_payload)

        print("=" * 114)

    # Save CSV
    if summary_records:
        csv_path = Path(output_csv)
        fieldnames = list(summary_records[0].keys())
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_records)
        print(f"\nBenchmark results saved to: {csv_path.resolve()}")
        if save_nc:
            print(f"Compressed .nc files saved to: {compressed_dir.resolve()}/")
        if reconstruct:
            print(f"Reconstructed OGGs saved to: {reconstruct_dir.resolve()}/")


if __name__ == "__main__":
    print("Direct execution of benchmark.py is no longer supported.")
    print("Please use: python3 neural_compress.py bench [options]")
    sys.exit(1)
