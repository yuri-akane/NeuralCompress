# NeuralCompress

this is an experimental project. not suitable for product use.
これは実験的プロジェクトです。そのままでの製品等での使用はお控えください。

**NeuralCompress**は、ニューラルオーディオコデック（離散トークン型コデック）とオプションのエントロピー可逆圧縮（LZMA / XZ preset 0–9）を組み合わせた圧縮・性能比較ベンチマークツールです。

超高圧縮オーディオアーカイバ（`.nc` コンテナ）としての機能と、各コデックの圧縮率・実効ビットレート・復元品質（MeanDiff / SNR・復元OGG）を客観的・主観的に評価するベンチマークの両方を提供します。

---

## 主な特徴

- **3種類のニューラルオーディオコデック**
  - **SNAC** (Hubert Siuzdak, 2024): マルチスケール階層RVQ（`24kHz` / `32kHz` / `44.1kHz`）。最低音質なら1 kbps未満。
  - **DAC** (Descript, 2023): `44.1kHz` / `24kHz` / `16kHz` フルバンド対応、音質重視。
  - **EnCodec** (Meta, 2022): 第1世代ニューラルコデックの基準（比較用）。可変ビットレート（`1.5〜24 kbps`）。
- **`.nc` ソリッドコンテナ（フォーマット v5）**
  - 単一の音声ファイル圧縮に加え、フォルダ内の複数曲および関連譜面テキスト（`BMS` / `BME` / `BML` / `PMS` / `BMSON` / `TXT`）を 1 本の `.nc` ファイルにまとめてアーカイブ。
  - 音声ファイル（`WAV` / `FLAC` / `OGG` / `MP3`）はニューラルコデックまたはOGGパススルーで圧縮格納し、テキストファイルは生バイナリとしてそのまま格納。
  - フォルダ階層を保持し、0バイトやヘッダのみの0秒音声ファイルも安全に格納・復元可能。
  - メタデータ自己内包型: 展開時はモデル名や周波数を指定する必要がなく、フォルダ構成や譜面テキストを含めて自動で判別・復元。
- **OGG パススルー機能**
  - ファイルサイズ基準（小さい順 `"smallest"` / 大きい順 `"largest"` / 無効 `"none"`）で指定割合（`ogg_passthrough_percent`）のファイルをニューラルコデックに通さず、OGG Vorbis に変換して `.nc` 内に直接格納可能。
  - 入力形式（`WAV` / `FLAC` / `MP3` / `OGG`）を問わずデコード後に設定品質（`ogg_passthrough_quality`）で OGG Vorbis へ変換して格納します。
- **エンコード時ノイズゲートフィルタ**
  - 全チャンネルが閾値（`noise_gate_threshold_db`）以下で一定時間（`noise_gate_min_duration_ms`）以上続く無音区間を自動検出し、非無音区間のみを境界フェード（`noise_gate_fade_ms`）付きでエンコードし、デコード時に元のタイムスタンプ通りゼロレベルを復元。
  - ニューラルコデック圧縮と OGG パススルーの双方で共通利用され、デコード時には不正な巨大無音割り当てを防ぐ安全上限（`decode_max_silence_sec`, デフォルト `300.0` 秒）を備えています。
- **LZMA/XZ コンテナ圧縮**
  - デフォルトで `.nc` コンテナ全体を LZMA/XZ（preset `9`）で圧縮します。
  - `--raw` / `--no-compress` を使うと LZMA をスキップして Raw ペイロードのまま保存できます（高速・ファイルサイズ大）。
  - ファイル間で LZMA の辞書を共有するソリッド圧縮により、1ファイルずつ個別圧縮するよりもさらに高圧縮になります。
- **OOM対策ストリーミング**
  - チャンク分割エンコード（`chunk_sec`, デフォルト `20.0` 秒）と分割デコード（`chunk_frames`, デフォルト `1024`）により、長尺音源でも RAM/VRAM 消費を一定に維持。
  - チャンク境界のクリックノイズを Overlap-Add クロスフェード（`overlap_frames`, デフォルト `32`）で除去。
- **ステレオ（マルチチャンネル）対応**
  - L/R を独立にエンコード（dual-mono）し、音場や広がりを損なわずに実効ビットレートを正確に反映。
- **ライセンス**
  - 対応している全モデルは MIT License です。

---

## サポートコデックとライセンス

| コデック名 | 開発元 / 年 | サンプリング周波数 | 標準ビットレート | ライセンス |
| :--- | :--- | :--- | :--- | :--- |
| **SNAC** | Hubert Siuzdak (2024) | 24 / 32 / 44.1 kHz | 0.98 〜 2.6 kbps | MIT |
| **DAC** | Descript (2023) | 44.1 / 24 / 16 kHz | 約 8.0 kbps (44kHz・9量子化器時) | MIT |
| **EnCodec** | Meta (2022) | 24 kHz | 1.5 〜 24 kbps | MIT |

---

## インストール

### 1. 動作要件
- Python 3.10 以上 (Python 3.11, 3.12, 3.15 で動作確認済み)
- PyTorch & Torchaudio（GPU / CUDA 推奨、MP3読み込みには `ffmpeg` 推奨）

```bash
# 基本ライブラリのインストール
pip install torch torchaudio soundfile transformers huggingface_hub

# 各コデックライブラリのインストール
pip install descript-audio-codec snac
```

> **NumPy 2.x 互換パッチについて:**
> NumPy 2.x 環境で DAC の依存関係がエラーを起こす問題は、スクリプト側で自動互換パッチを適用しているため、NumPy をダウングレードする必要はありません。

---

## 使い方 (CLI)

`neural_compress.py` からすべての機能（`encode`, `decode`, `bench`）を利用できます。

### 1. 音声を圧縮する (`encode`)

#### ① 1ファイルを単一の `.nc` ファイルに圧縮:
```bash
# SNAC（constants.py のデフォルト: 44kHz）で圧縮（デフォルトで LZMA preset 9）
python3 neural_compress.py encode input.wav -o music.nc --codec snac

# LZMAをスキップしてRaw保存（高速・ファイルサイズ大）
python3 neural_compress.py encode input.wav -o music.nc --codec snac --raw
```

#### ② フォルダ内の全楽曲・譜面テキストを「1本の `.nc` アーカイブ」にまとめて圧縮:
```bash
# BMS/bmson 楽曲フォルダ丸ごと 1 つのファイルにソリッド圧縮（音声はニューラル圧縮/OGGパススルー、テキストはバイナリ保持、オプションでLZMA/XZ圧縮）
python3 neural_compress.py encode ./bms_folder/ -o ./compressed_files/ --codec snac
```

#### ③ フォルダ内の全音声を「1曲ずつ個別の `.nc`」として一括変換:
```bash
python3 neural_compress.py encode ./wav_folder/ -o ./compressed/ --separate --codec dac
```

---

### 2. 圧縮ファイルを復元する (`decode`)

展開時はコデックの指定が不要です（`.nc` ファイル内のヘッダーから自動認識されます）。
複数ファイルアーカイブのデコードはデフォルトで **OGG** 形式に出力されます。単一ファイルの場合は出力パスの拡張子（`.wav` / `.ogg` / `.flac`）で形式を指定できます。

#### ① 1ファイルを展開:
```bash
python3 neural_compress.py decode music.nc -o restored.ogg
```

#### ② まとめてアーカイブされた `.nc` から全曲を一括展開:
```bash
# アーカイブ内の全ファイルを元のファイル名・ディレクトリ構成・サンプリング周波数で復元
python3 neural_compress.py decode my_album.nc -o ./restored_album/
```

---

### 3. コデック間の圧縮率比較ベンチマークを実行する (`bench`)

フォルダまたはファイルに対して、設定されたすべてのコデックで一括処理を行い、圧縮率と復元音声を出力します。

```bash
# constants.py の設定でベンチマーク実行（デフォルトで LZMA preset 9）
python3 neural_compress.py bench test_audio/

# コデックとCSV出力先を指定して実行
python3 neural_compress.py bench test_audio/ --codecs snac,dac --output_csv results.csv
```

複数音声またはテキストファイルが含まれるフォルダの場合は、**Folder Solid Archive Summary** としてソリッド `.nc` サイズと個別 `.nc` 合計サイズの比較、および平均 `MeanDiff` / `SNR` も表示されます。

#### 出力生成物:
- `compression_summary.csv`: 格納方式（`neural` / `ogg_passthrough`）、ファイルサイズ、トークン数、理論/実効ビットレート（kbps）、圧縮率（%）、削減率（%）、`mean_abs_diff`、`snr_db`、エンコード時間の一覧表。
- `compressed_files/`: 実際に生成された各モデルの `.nc` コンテナファイル（単体およびフォルダ全体のソリッドアーカイブ。そのまま `decode` 可能）。
- `reconstructed_audio/`: 人間の耳で試聴・A/Bテスト比較するための復元 OGG ファイル群。

---

### 4. CLI オプション一覧

| オプション | 対象コマンド | 説明 |
| :--- | :--- | :--- |
| `--codec` | encode, bench | コデック指定（`bench` では `--codecs` のエイリアスとしてカンマ区切り指定可）: `snac`, `dac`, `encodec` |
| `--codecs` | bench | カンマ区切りでコデックを複数指定 (例: `snac,dac`) |
| `--output_csv` | bench | 結果CSVの出力先パスを指定（`constants.py` を上書き） |
| `--separate` | encode | ソリッドアーカイブではなく1ファイルずつ個別 `.nc` として保存 |
| `--archive` | encode | ソリッドアーカイブモードを強制 |
| `--mono` | encode, bench | モノラルに強制ミックスダウン |
| `--raw` / `--no-compress` | encode, bench | LZMA圧縮を行わずRawのまま保存（デフォルトのLZMA圧縮を無効化） |
| `--lzma-preset N` | encode, bench | LZMA圧縮プリセット N を指定（`0`–`9`、デフォルトは `constants.py`） |
| `--snac_model` | encode, bench | SNACモデル: `24khz`, `32khz`, `44khz` |
| `--dac_nq N` | encode, bench | DACの量子化器数（`1`–`9`） |
| `--encodec_bw` | encode, bench | EnCodecの目標ビットレート: `1.5` / `3.0` / `6.0` / `12.0` / `24.0` kbps |

---

## 設定ファイル (`constants.py`)

`constants.py` の主な設定項目（一部は CLI オプションで上書き可能）:

```python
chunk_sec      = 20.0        # エンコード分割チャンク長（秒）
chunk_frames   = 1024        # デコード分割フレーム数
overlap_frames = 32          # OLAクロスフェード重複フレーム数

input_dir         = "test_audio"
output_csv        = "compression_summary.csv"
compressed_dir    = "compressed_files"
reconstructed_dir = "reconstructed_audio"

reconstruct    = True        # ベンチマーク時に復元音声(OGG)を保存
save_nc        = True        # ベンチマーク時に .nc ファイルを保存
force_mono     = False       # False: ステレオ/マルチチャンネル維持（デフォルト）

enabled_codecs = ["encodec", "dac", "snac"]

compress_nc    = True        # デフォルト: LZMA/XZ圧縮有効
lzma_preset    = 9           # LZMAプリセット（0–9; 9が最大圧縮）

codec_params = {
    "encodec": {"bandwidth": 24.0, "model_name": "facebook/encodec_24khz"},
    "dac":     {"n_quantizers": 9, "model_type": "44khz"},
    "snac":    {"model_type": "44khz"},
}

# エンコード時フィルタ（ノイズゲート; ニューラル圧縮・OGGパススルー共通）
enable_noise_gate          = True
noise_gate_threshold_db    = -70.0   # 無音とみなす振幅閾値 (dBFS)
noise_gate_min_duration_ms = 500.0   # 無音とみなす最小連続時間 (ms)
noise_gate_fade_ms         = 5.0     # 有音/無音境界のクリック防止フェード長 (ms)
decode_max_silence_sec     = 300.0   # デコード時に許容する最大無音長 (秒)

# OGG パススルー設定
ogg_passthrough_mode    = "smallest" # "largest" | "smallest" | "none"
ogg_passthrough_percent = 30.0       # パススルー対象とするファイルの割合 (0.0〜100.0%)
ogg_passthrough_quality = 0.7        # OGG Vorbis 品質設定 (0.0〜1.0)
```

---

## 圧縮フォルダ型 FUSE マウント (`ncmount`)

`ncmount.py` は `.nc` アーカイブを含むディレクトリを **Read-Only の FUSE ファイルシステム（圧縮フォルダ）** としてマウントします。通常のファイルやフォルダはそのままパススルーしつつ、`song.nc` を拡張子なしの仮想ディレクトリ `song/` として透過的に閲覧・再生できます。

### 主な特徴
- **`torch` 非依存の高速 `ls` / `stat`**: `ncmount_vfs.py` は Python 標準ライブラリ（`lzma`, `struct`, `json`）のみで `.nc` のメタデータとテキストファイルを取り出し、音声の先頭44バイト（RIFF/WAVE ヘッダ）はデコードなしでオンザフライ合成します。
- **`.wav` 統一表示**: `.nc` 内の音声エントリ（`neural`・`ogg_passthrough` ともに）をすべて 16-bit PCM の `.wav` として公開し、読み込み時にオンデマンドデコードします。
- **Singleflight & LRU キャッシュ**: 同一トラックへの同時読み込みを1回のデコードに集約し、デコード済み WAV をインメモリ LRU キャッシュで保持します。
- **VRAM / OOM 対策**: `torch.inference_mode()` + 即時 `.detach().cpu()`、定期的な `torch.cuda.empty_cache()`、CUDA OOM 時の CPU 自動フォールバック、アイドルタイムアウトによるモデル・VRAM 自動解放を備えています。

### インストールと使い方

`ncmount` は `fusepy` を使用します（システム側に `libfuse.so.2` と `fusermount` が必要です）:

```bash
pip install fusepy
```

マウント・アンマウント:

```bash
mkdir -p ./mounttmp
python3 ncmount.py ./source_dir ./mounttmp
# フォアグラウンドで起動する場合:
# python3 ncmount.py -f ./source_dir ./mounttmp

# アンマウント:
fusermount -u ./mounttmp   # または: umount ./mounttmp
```

主なオプション:
- `--device {auto,cpu,cuda}`: デコードデバイス指定（デフォルト: `auto`）
- `--cache-mb N`: インメモリ LRU WAV キャッシュの上限 MiB（デフォルト: `512`）
- `--vfs-cache-size N`: パース済み `.nc` インデックスのキャッシュ上限数（デフォルト: `32`）
- `--idle-unload-sec S`: 無操作時にコデックモデルと VRAM を解放する秒数（`0` で無効、デフォルト: `60`）
- `--allow-other` / `-f, --foreground` / `-v, --verbose`

---

## ディレクトリ構成

```text
compress/
├── neural_compress.py     # 総合エントリポイント (encode, decode, bench)
├── cli.py                 # CLIパーサーとサブコマンドディスパッチ
├── config.py              # AppConfig データクラス; constants.py + CLIオーバーライドをロード
├── constants.py           # 一括設定（チャンク長、コデック、フィルタ、パススルー、LZMAなど）
├── benchmark.py           # ベンチマーク実装（neural_compress.py bench 経由で呼び出し）
├── audio_decoder.py       # マルチフォーマット音声ロード/保存（WAV/FLAC/OGG/MP3）およびテキスト収集
├── container.py           # .nc v5 コンテナの pack / unpack（ソリッドアーカイブ・OGGパススルー・XZ自動判定）
├── metrics.py             # トークン数・理論/実効ビットレート・圧縮率・復元品質(MAE/SNR)計算
├── encode_filters.py      # エンコード時フィルタパイプライン（NoiseGateFilter・デコード時無音上限チェック）
├── ogg_passthrough.py     # OGG Vorbis パススルー対象選定およびエンコード/デコード処理
├── ncmount.py             # Read-Only FUSE ファイルシステム（圧縮フォルダ）CLI・Operations
├── ncmount_vfs.py         # 標準ライブラリのみの .nc VFS インデックス・仮想ルータ・WAVヘッダ合成
├── ncmount_audio.py       # オンデマンド WAV デコード・Singleflight・LRUキャッシュ・VRAM解放管理
├── neural_codecs/         # コデック実装パッケージ
│   ├── __init__.py        # レジストリ・遅延ファクトリ関数
│   ├── base.py            # BaseCodecCompressor（チャンクストリーミング・OLAクロスフェード・ステレオ処理）
│   ├── snac.py            # SNAC 実装（マルチスケールRVQパッキング）
│   ├── dac.py             # DAC 実装（44kHz / 24kHz / 16kHz）
│   └── encodec.py         # EnCodec 実装
├── compressed_files/      # 出力：圧縮 .nc バイナリ保存先
└── reconstructed_audio/   # 出力：復元OGG音声保存先
```

---

## ライセンス

本リポジトリのコードは MIT License で提供されています。各モデルの事前学習済み重みのライセンスについては、上記「サポートコデックとライセンス」をご参照ください。
