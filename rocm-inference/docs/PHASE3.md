# Phase 3 記録 — 推論のみ ROCm 移植

- 実施日: 2026-08-13
- 結果: **完了**(完了条件2つとも達成)

## 完了条件の判定

| 条件 | 結果 |
|---|---|
| ① gfx1151 上でエンドツーエンド推論が完走し、CPU版と出力がおおむね一致 | ✅ **27/27件で完全一致**(おおむねではなく完全一致) |
| ② 「こんにちは」の推論が0.3秒以下(ウォームアップ後の純粋な推論時間) | ✅ **最大 0.0765秒**(合格ラインの約1/4) |

## 環境

| 項目 | 値 |
|---|---|
| ディレクトリ | `~/nemo-rocm-verify/env-rocm/`(CPU版とは別の uv プロジェクト / 独自 `uv.lock`) |
| Python | 3.12.13 |
| torch | `2.9.1+rocm7.13.0`(`https://repo.amd.com/rocm/whl/gfx1151/`) |
| triton | `3.5.1+rocm7.13.0` |
| HIP | 7.13.99004-3309c6114a |
| GPU | Radeon 8060S Graphics / gfx1151(capability (11,5)) |
| `HSA_OVERRIDE_GFX_VERSION` | **未設定**(ネイティブ gfx1151 ビルドのため設定してはいけない) |
| NeMo Speech | `<NeMo Speech repo>` @ `ef41369156` を editable 参照(CPU版と同一チェックアウト) |

### uv 設定でハマった点

`torch==2.9.1+rocm7.13.0` は `rocm[libraries]==7.13.0` に依存し、その sdist は AMD インデックスにしか無い。
uv 既定の `first-index` 戦略では PyPI で探して見つからず

```
Because there is no version of rocm[libraries]==7.13.0 and torch==2.9.1+rocm7.13.0
depends on rocm[libraries]==7.13.0, we can conclude that torch cannot be used.
```

で解決に失敗する。**`[tool.uv] index-strategy = "unsafe-best-match"` が必須**。

また CPU版と同じく `environments = ["sys_platform == 'linux'"]` を入れて、NeMo 側 `pyproject.toml` の
darwin / cu12 / cu13 向け torch インデックス指定を解決対象から外す必要がある。

## 移植パッチ(1箇所のみ)

### `nemo/core/utils/cuda_python_utils.py`

```python
 if not torch.cuda.is_available():
     raise EnvironmentError("CUDA is not available")
+
+    # On a ROCm/HIP build `torch.cuda.is_available()` is True but there is no CUDA driver:
+    # cuda-python would fail to dlopen libcuda.so.1 and raise a bare RuntimeError, which
+    # callers such as `maybe_enable_cuda_graphs` do not catch. Report it as an unsupported
+    # environment instead, so they fall back to the non-graph decoding path.
+    if torch.version.hip is not None:
+        raise EnvironmentError("CUDA graphs with conditional nodes are not supported on ROCm/HIP")
```

**症状**: ROCm では `torch.cuda.is_available()` が True を返すため CPU 用のガードを素通りし、
cuda-python が `libcuda.so.1` の dlopen に失敗して `RuntimeError` を投げる。
呼び出し元 `label_looping_base.maybe_enable_cuda_graphs()` は
`(ImportError, ModuleNotFoundError, EnvironmentError)` しか捕捉しないため、例外がそのまま伝播して
**モデル生成ごと失敗**する:

```
[NeMo E] Model instantiation failed!
    Target class: nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt
    Error(s): Failed to dlopen libcuda.so.1
TypeError: Can't instantiate abstract class ASRModel without an implementation for
abstract methods 'setup_training_data', 'setup_validation_data'
```

(最後の TypeError は二次被害。具象クラスの生成に失敗した結果、抽象基底の `ASRModel` を
直接インスタンス化しようとして出るもので、原因ではない)

**テスト**: `tests/core/test_cuda_python_utils.py` を追加。修正前は ROCm ケースが fail、修正後 2 passed。
isort / black 24 チェック済み。

**副次効果**: `tests/collections/asr/decoding/test_cuda_graph_rnnt_greedy_decoding.py` の
conditional node 系テストが ROCm 上でエラーではなく正しく skip されるようになった(4 passed / 14 skipped)。

## CUDA 依存箇所の洗い出し結果

| 懸念(仕様書) | 実際 |
|---|---|
| CUDA Graphs | **完全無効化は不要**。conditional node を使う `full_graph` モードだけが使えず、`no_while_loops` モード(PyTorch while ループ + HIP graphs による部分グラフ)で動作する。速度面のメリットは維持されている |
| Flash Attention | **対応不要**。このモデルの encoder は `self_attention_model: rel_pos`(相対位置エンコーディング)で、`nemo/collections/asr/` に `flash_attn` の import 自体が存在しない |
| RNNT loss (`warprnnt_numba`) | ロード時に初期化されるだけでデコード経路では呼ばれない。CPU / ROCm とも影響なし |
| その他 CUDA 専用 API | `torch.cuda.CUDAGraph` / `cuda.bindings` を使う箇所は `streaming_encoder_cuda_graphs.py`(`use_cuda_graphs=True` のときのみ、既定 False)、`ctc_batched_beam_decoding.py` / `rnnt_malsd_batched_computer.py`(beam search 用。本モデルは `greedy_batch` なので未使用)。いずれも今回の推論経路に入らない |

実行時に確認した内容:

```
cuda_graphs_mode : no_while_loops
allow_cuda_graphs: True
torch.version.hip: 7.13.99004-3309c6114a
Reason: CUDA graphs with conditional nodes are not supported on ROCm/HIP
```

なお cache-aware モデルは `compute_dtype != float32` を明示的に `NotImplementedError` で拒否するため、
**すべて float32 での実行**。fp16/bf16 による追加の高速化余地は無い。

## 品質比較(CPU版 vs ROCm版)

同一の27件(バッチ9 + ストリーミング160ms 9 + ストリーミング1120ms 9)を両環境で実行:

**27/27 件で出力が完全一致。**

原文との比較も CPU 版と同一で、25/27 が完全一致、
不一致は `ritsu_river` のバッチ(「一本で」)と 160ms(「みっとんで」)の2件のみ。
これは Phase 1 と同じ音源固有の認識誤りで、ROCm 移植による劣化ではない。

判定用一覧: `results/phase3_rocm_review.md`

## 速度計測

計測方法: モデルロード済み・ウォームアップ5回の後、20回計測した中央値。
`torch.cuda.synchronize()` を各イテレーションの計測内に含む。
`transcribe()` は呼び出しごとに Lhotse dataloader を再構築するため、
**encoder forward + RNNT デコードのみ**を計測(`scripts/benchmark.py`)。

| 音源 | 長さ | CPU中央値 | ROCm中央値 | 高速化 |
|---|---|---|---|---|
| human_greeting | 3.75s | 0.2397s | **0.0765s** | 3.13x |
| human_mountain | 4.00s | 0.2840s | 0.0861s | 3.30x |
| human_river | 4.00s | 0.2826s | 0.0837s | 3.38x |
| ritsu_greeting | 1.35s | 0.1721s | **0.0519s** | 3.32x |
| ritsu_mountain | 2.65s | 0.2439s | 0.0799s | 3.05x |
| ritsu_river | 2.41s | 0.2210s | 0.0624s | 3.54x |
| zundamon_greeting | 1.56s | 0.1703s | **0.0523s** | 3.26x |
| zundamon_mountain | 2.95s | 0.2412s | 0.0799s | 3.02x |
| zundamon_river | 2.81s | 0.2310s | 0.0781s | 2.96x |

**「こんにちは」3音源の中央値の最大は ROCm で 0.0765秒**(合格ライン0.3秒に対し約4倍の余裕)。
実行ごとのばらつきは min/max で1%以内と安定。

平均高速化は約 **3.2倍**。

### Phase 1 の数値との差について

Phase 1 で報告した CPU 0.46秒は `transcribe()` 経由の値で、呼び出しごとの
Lhotse dataloader 構築コストを含んでいた。仕様書が要求する「純粋な推論時間」で測り直すと
CPU でも 0.24秒であり、**CPU 単体でも0.3秒ラインは満たす**。ROCm はそこからさらに3.2倍。

## 再現手順

```bash
# ROCm環境の構築
cd ~/nemo-rocm-verify/env-rocm
uv venv --python 3.12
uv sync

# GPU確認
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# バッチ推論(9件)
cd ~/nemo-rocm-verify
env-rocm/.venv/bin/python scripts/transcribe_batch.py \
  --audio-dir audio/16k_pad --lang ja-JP --device cuda --out results/rocm_batch.jsonl

# ストリーミング推論(160ms / 1120ms、各9件)
cd <NeMo Speech repo>
for ctx in "56,1" "56,13"; do
  tag=$(echo $ctx | tr ',' '_')
  ~/nemo-rocm-verify/env-rocm/.venv/bin/python \
    examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
    pretrained_name=nvidia/nemotron-3.5-asr-streaming-0.6b \
    dataset_manifest=~/nemo-rocm-verify/audio/phase1_pad.json \
    output_path=~/nemo-rocm-verify/results/rocm_stream_${tag} \
    target_lang=ja-JP strip_lang_tags=true att_context_size="[$ctx]" cuda=0 batch_size=1
done

# 速度計測
cd ~/nemo-rocm-verify
env-rocm/.venv/bin/python scripts/benchmark.py \
  --audio-dir audio/16k_pad --device cuda --runs 20 --warmup 5 --out results/bench_rocm.json
```
