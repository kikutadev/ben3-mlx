# BEN3 MLX

[English](README.md) | 日本語

[![BEN3 MLX — 背景除去の比較](docs/assets/gallery-preview.jpg)](https://kikutadev.github.io/ben3-mlx/index-ja.html)

**[比較ギャラリー](https://kikutadev.github.io/ben3-mlx/index-ja.html)** · [性能検証](https://kikutadev.github.io/ben3-mlx/performance-ja.html) · [モデルウェイト](https://huggingface.co/kikuta/BEN3-MLX)

公開されている[BEN3](https://github.com/PramaLLC/BEN3)の生成器を、Apple Silicon向けにMLXでネイティブ実装した背景除去ツールです。推論時にPyTorch、Transformers、CUDAは不要です。

## 特徴

- FP16・FP32のネイティブ推論とウェイトの自動ダウンロード
- 元画像の解像度を維持したアルファマスク・透過PNGの出力
- メモリ使用量を抑えた一括処理と、透過情報を可逆保存する動画処理
- 複数マスクの統合、輪郭補正、前景色補正に対応
- Attention、畳み込み、マスク選択、高解像度出力処理の最適化

## 性能

Apple M1 Max（32 GB）、モデル入力1024 × 1024、バッチサイズ1で計測。

| 精度 | PyTorch MPS | MLX | 高速化率 |
|---|---:|---:|---:|
| FP16 | 609.2 ms | 287.3 ms | **2.12×** |
| FP32 | 682.6 ms | 384.2 ms | **1.78×** |

同一ウェイト・同一正規化入力の2画像を使用し、ウォームアップ後の推論時間を同期計測。MPSのCPUフォールバックは無効化しています。MLXアロケータのピーク使用量はFP16で1.59 GB、FP32で3.19 GB、低メモリFP16ストリーミング（バッチ1）で1.22 GBです。プロセス全体のメモリ使用量ではありません。[GPU比較データ](benchmarks/mps-current-20261204.json) · [ストリーミング計測データ](benchmarks/video-batch-current-20261204.json)

### 背景除去精度

AIM-500の全500画像を元解像度の正解アルファで評価。FP16、モデル入力1024px。

| 指標 | 選択マスク | マスク統合＋輪郭補正 |
|---|---:|---:|
| アルファMAE ↓ | 0.016271 | 0.015367 |
| 半透明領域のMAE ↓ | 0.215260 | 0.166280 |
| 勾配誤差 ↓ | 37.567755 | 21.394941 |
| IoU ↑ | 0.935125 | 0.941634 |

オプションのマスク統合と輪郭補正により、半透明領域のMAEは**22.75%減少**、勾配誤差は**43.05%減少**。画像全体のMAEは413枚で改善し、87枚で悪化しました。評価にはリビジョンを固定したAIM-500ミラーを使用しており、オリジナルのアーカイブとの一致は独立に検証していません。[画像別評価データ](benchmarks/aim-full-20261204.json)

### 高解像度出力

| 処理 | 改善前 | 改善後 |
|---|---:|---:|
| 8Kアルファ再構成 | 11.8–13.3 ms | 2.4–3.1 ms |
| 8K輪郭補正 | 495–504 ms | 180–185 ms |
| 8K RGBA推論（輪郭・前景色補正あり） | 3.44–3.62 s | 1.53–1.57 s |
| 4K可逆動画出力（8フレーム、FFV1） | 6.34 s | 3.87 s |

各行は拡大した動画フレームを使用した、直前の実装との比較です。検証した出力は完全一致しています。出力処理の高速化であり、共通の基準に対するモデル全体の高速化率ではありません。[測定条件と詳細](https://kikutadev.github.io/ben3-mlx/performance-ja.html) · [実測データ](benchmarks/)

## インストール

Apple Silicon搭載Mac、Python 3.10以上、MLX 0.30以降が対応するmacOSが必要です。

```sh
pip install git+https://github.com/kikutadev/ben3-mlx.git
ben3-mlx input.jpg -o output --precision fp16
```

初回実行時に対応する[FP16またはFP32のウェイト](https://huggingface.co/kikuta/BEN3-MLX)を自動取得します。ローカルのウェイトを使用する場合は `--weights path/to/model.safetensors` を指定してください。

### Python

```python
from PIL import Image
from ben3_mlx import BEN3

model = BEN3(precision="fp16")
model.inference(Image.open("input.jpg")).save("foreground.png")
```

ギャラリーと同じ設定を使用する場合：

```python
model = BEN3(
    precision="fp16",
    hypothesis_ensemble=True,
    refine_edges=True,
    decontaminate=True,
)
```

APIはRGBA画像を返します。標準のモデル入力は1024 × 1024で、アルファを元画像の解像度に再構成します。入力画像に既存のアルファがある場合は置き換えます。

### オプション

| オプション | 用途 |
|---|---|
| `--precision fp16` | 高速推論（画像CLIの標準はFP32） |
| `--low-memory` | 中間テンソルのピークメモリを削減 |
| `--batch-size 2` | 画像の一括処理 |
| `--mask` | グレースケールのアルファマスクも保存 |
| `--hypothesis-ensemble` | 一致度の高いマスクを平均化 |
| `--refine-edges` | アルファ境界の補正 |
| `--decontaminate` | 輪郭付近に残る背景色の軽減 |
| `--flip-ensemble` | 元画像と左右反転画像の予測を平均化 |
| `--aspect` | 長方形のモデル入力を使用（精度と速度のトレードオフ） |

全引数は `ben3-mlx --help` で確認できます。Pythonの一括処理APIは `model.inference(images, batch_size=2)`、ストリーミングAPIは `model.iter_inference(images, batch_size=1)` と `model.iter_masks(images, batch_size=1)` です。

### 動画

FFmpegが必要です。

```sh
ben3-mlx-video input.mp4 -o foreground.mov --refine-edges
ben3-mlx-video input.mp4 -o foreground.mkv --low-memory
```

MOV（qtrle）とMKV（FFV1）はRGBAを可逆保存します。動画CLIの標準設定はFP16・バッチ1です。`--temporal` はフレーム間のアルファを安定化し、`--keyframe-reuse` は動きの少ないフレームでマスクを近似します。いずれもアーティファクトが生じる可能性があります。出力は音声なし・固定フレームレートです。

## 制約

非公開のMHFNetではなく、公開されているBEN3の生成器を使用しています。透明物体の内部や、前景の判別が難しい画像、遮蔽物がある画像は依然として課題です。オプションの補正がすべての画像を改善するとは限りません。M1 Maxでの1024px・FP16ストリーミング推論は約3.39 fps（エンコード除外）です。

## ライセンス

実装：[MIT](LICENSE)。モデルウェイトにはDINOv3のパラメータが含まれ、[DINOv3ライセンス](DINOV3_LICENSE.md)および上流モデルの利用条件が適用されます。ウェイトの出典は[モデルカード](https://huggingface.co/kikuta/BEN3-MLX)を参照してください。

上流プロジェクト：[BEN3](https://github.com/PramaLLC/BEN3)、[DINOv3](https://github.com/facebookresearch/dinov3)、[DPT](https://github.com/isl-org/DPT)、[S3OD](https://github.com/KupynOrest/s3od)。
