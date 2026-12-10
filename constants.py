"""
Constants and Configuration for NeuralCompress.
Direct configuration values used across the project.
"""

# OOM防止のためのエンコード分割チャンク長 (秒)
chunk_sec = 20.0

# OOM防止のためのデコード分割フレーム数
#メモリがすぐ足りなくなるので適宜減らしてください
chunk_frames = 1024

# チャンク境界のクリックノイズを防止するクロスフェード重複フレーム数 (DAC 44.1kHz時: 32フレーム ≒ 約0.37秒)
# 公式の#PR96と同じ方針で実装
overlap_frames = 32

# ==============================================================================
# 一般設定 (General Settings)
# ==============================================================================
input_dir = "test_audio"
output_csv = "compression_summary.csv"
compressed_dir = "compressed_files"
reconstructed_dir = "reconstructed_audio"

# 出力オプション@benchmark
reconstruct = True    # 聴き比べ用復元 WAV を保存
save_nc = True        # benchmark時に.ncを保存するかどうか

# 音声処理設定
force_mono = False    # True: モノラル強制変換, False: ステレオ/マルチチャンネル維持

# 評価対象コデック一覧 (登録名: encodec, dac, snac など)
enabled_codecs = ["encodec", "dac", "snac"]

# ==============================================================================
# コンテナ設定 (.nc Container Settings)
# ==============================================================================
# .nc 保存時に全体を LZMA(XZ) 圧縮するかどうか (True: xz圧縮, False: 無圧縮Raw)
compress_nc = True
# LZMA 圧縮プリセット (0-9, 9が最高圧縮)
lzma_preset = 9

# ==============================================================================
# コデック固有設定 (Codec-Specific Settings)
# ==============================================================================
codec_params = {
    "encodec": {
        "bandwidth": 24.0,
        "model_name": "facebook/encodec_24khz",
    },
    "dac": {
        "n_quantizers": 9,
        "model_type": "44khz",
    },
    "snac": {
        "model_type": "44khz",
    },
}

# ==============================================================================
# エンコード時フィルター設定 (Encode Filter Settings)
# ==============================================================================
# ノイズゲート: 指定dB以下が指定ms以上続いた区間をゼロレベルとして高圧縮する
enable_noise_gate = True
noise_gate_threshold_db = -70.0     # 無音とみなす振幅閾値 (dBFS)
noise_gate_min_duration_ms = 500.0  # 無音とみなす最小連続時間 (ms)
noise_gate_fade_ms = 5.0            # 有音/無音境界のクリック防止フェード長 (ms)
decode_max_silence_sec = 300.0      # デコード時に許容する最大無音長 (秒, 5分 = 300秒)

# ==============================================================================
# OGG パススルー設定 (OGG Passthrough Settings)
# ==============================================================================
# ニューラルコデックをスキップし、OGG Vorbis に変換してそのまま格納するポリシー。
# 対象ファイルはWAV/FLAC/MP3等どの入力形式でもOGGに変換して格納される。
#
# ogg_passthrough_mode:
#   "largest"  : ファイルサイズが大きいものから ogg_passthrough_percent % をパススルー
#   "smallest" : ファイルサイズが小さいものから ogg_passthrough_percent % をパススルー
#   "none"     : パススルー無効（全ファイルをニューラルコーデックで処理）
# percent <= 0.0 でも ogg_passthrough_sec 超えのファイルは OGG パススルーになります。
ogg_passthrough_mode = "largest"

# パススルー対象とするファイルの割合 (0.0〜100.0 %)
ogg_passthrough_percent = 5.0

# パススルー対象とするファイルの秒数 (この秒数より長いものはoggで格納、短いものはニューラルコデックで圧縮)
ogg_passthrough_sec = 5.0

# OGG Vorbis 品質設定 (0.0〜1.0)
# 1.0 = 最高品質・最大サイズ, 0.0 = 最低品質・最小サイズ
# soundfile の compression_level = 1.0 - ogg_passthrough_quality として渡される
ogg_passthrough_quality = 0.6

# OGG パススルー対象音声のうち、各アクティブ区間の末尾から最大何秒をニューラルコデックで圧縮するか
# 0.0 以下の場合は従来通り全体を OGG パススルーとして格納する
# 例 (20.0 の場合):
#   - 60秒の音声 -> 先頭40秒 OGG + 末尾20秒 Neural
#   - 15秒の音声 -> 全体15秒 Neural
#   - 80秒 (20秒有音+40秒無音+20秒有音, 無音skip ON) -> 20秒 Neural + 無音skip + 20秒 Neural
ogg_passthrough_tail_neural_sec = 5.0

# OGG パートと Neural パートの結合部分に合成するクロスフェード (fade out / fade in) の長さ (ms)
ogg_passthrough_crossfade_ms = 50.0

