# Phase 0 記録 — CPUオフロード版ビルド

- 実施日: 2026-08-13
- 結果: **完了**(完了条件「モデルロード成功 + 日本語指定でダミー音声1本の推論がエラーなく完走」を満たす)

## 環境

| 項目 | 値 |
|---|---|
| OS | Ubuntu 26.04 LTS |
| Python | 3.12.13(uv管理、`env-cpu/.python-version` で固定) |
| uv | 0.11.2 |
| NeMo Speech | `nemo-toolkit==3.1.0+ef41369156` |
| fork base (Phase 4用) | `NVIDIA-NeMo/Speech` @ `ef41369156bd4998a707ab1078c61dfc97410a7d`(タグ `v3.0.0` の96コミット後) |
| torch | `2.13.0+cpu`(`download.pytorch.org/whl/cpu`) |
| torchaudio | `2.11.0+cpu` |
| transformers | 5.15.0 |
| lhotse | 2.0.0a3 |
| モデル | `nvidia/nemotron-3.5-asr-streaming-0.6b` snapshot `1c8deaecc64b91f034d73e08dd8b64625eb3395d` |

ディレクトリ構成:

```
~/nemo-rocm-verify/
  env-cpu/       CPU用uvプロジェクト(pyproject.toml + uv.lock + .venv)
  scripts/       推論スクリプト
  audio/         評価用音声
  results/       推論結果(JSONL / JSON)
```

`env-cpu/pyproject.toml` の要点:

- `requires-python = "==3.12.*"`
- `nemo-toolkit = { path = "<NeMo Speech repo>", editable = true }` — Phase 3でROCmパッチを当てる同一チェックアウトを共有
- `torch`/`torchaudio` は `pytorch-cpu` インデックスに固定
- `[tool.uv] environments = ["sys_platform == 'linux'"]`
  — これがないと、NeMo側 `pyproject.toml` の darwin→pypi / cu12・cu13→CUDA というtorchインデックス指定と衝突して
  `Requirements contain conflicting indexes for package torch` で解決に失敗する

## モデル

- クラス: `EncDecRNNTBPEModelWithPrompt`(FastConformer-CacheAware-RNNT with Prompt)
- パラメータ数: 638.0M
- ロード時間: 約25秒(CPU)
- デフォルト `att_context_size`: `[56, 3]`

## 日本語の指定方法(重要)

**プロンプトキーは `ja-JP`。単体の `ja` は `prompt_dictionary` に存在せず拒否される。** → prompt id **10**

指定経路は2つあり、挙動が異なる:

### 1. ストリーミングスクリプト(推奨・素直)

`examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py` の
`target_lang=ja-JP` がそのままモデル側のプロンプトに反映される
(ログ: `Inference prompt set to 'ja-JP' (index 10)`)。

### 2. `model.transcribe()`(バッチ)— 落とし穴あり

`model.transcribe(audio=[wavパス], target_lang='ja-JP')` は **動かない**。理由:

- プロンプトは `cut.supervisions[0].language`(manifestの `lang` フィールド)から解決される。
  音声パスだけを渡すと合成manifestに `lang` が無く、`ValueError: Unknown prompt key: 'None'` になる
- さらに `_setup_transcribe_dataloader` は `default_prompt_mode` を設定しないため既定の `unified` が効き、
  **言語が分かっていても約50%のサンプルで言語非依存の `auto` プロンプトが選ばれてしまう**
  (`nemo/collections/asr/data/audio_to_text_lhotse_prompt_index.py` の `_get_prompt_index_for_cut`)

対策として `scripts/transcribe_batch.py` は自前でmanifestを書き出し、各行に
`"lang": "ja-JP"` と `"prompt_mode": "langID"` を入れている
(manifestの余剰キーは `cut.custom` に入り、そこからper-cutのprompt_modeが読まれる)。
これでNeMo本体に手を入れずに言語を強制できる。

## ストリーミングのチャンクサイズ対応

`att_context_size = [左context, 右context]`(単位は80msフレーム)。チャンク長 = (右context + 1) × 80ms。

| 仕様書のチャンクサイズ | `att_context_size` |
|---|---|
| 160ms | `[56, 1]` |
| 1120ms | `[56, 13]` |

## スモークテスト結果(CPU)

音声: FLEURS `ja_jp` test の先頭サンプル(16kHz mono WAV, 10.44秒)を `audio/dummy_ja.wav` として保存。

- 原文: `インターネットで 敵対的環境コース について検索すると おそらく現地企業の住所が出てくるでしょう`

| モード | 推論時間 | 出力 |
|---|---|---|
| バッチ | 0.897s | インターネットで敵体的環境コースについて検索すると、おそらく現地企業の住所が出てくるでしょう。 |
| ストリーミング `[56,1]` (160ms) | — | インターネットで敵体的環境コースについて検索するとおそらく現地企業の住所が出てくるでしょう。 |
| ストリーミング `[56,13]` (1120ms) | — | インターネットで敵体的環境コースについて検索すると、おそらく現地企業の住所が出てくるでしょう。 |

3モードとも実用水準。差異は「敵対的」→「敵体的」のみ。

英語音声(`audio/dummy_en.wav`)に `en-US` を指定した場合も正しく転写された。
同じ英語音声に `ja-JP` を強制すると空文字列が返る = 言語プロンプトが実際に効いていることの傍証。

## 実行方法

```bash
cd ~/nemo-rocm-verify/env-cpu

# バッチ
.venv/bin/python ../scripts/transcribe_batch.py \
  --audio ../audio/dummy_ja.wav --lang ja-JP --device cpu --out ../results/out.jsonl

# ストリーミング(att_context_size は [56,1] または [56,13])
cd <NeMo Speech repo>
~/nemo-rocm-verify/env-cpu/.venv/bin/python \
  examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
  pretrained_name=nvidia/nemotron-3.5-asr-streaming-0.6b \
  dataset_manifest=<manifest.json> output_path=<out.json> \
  target_lang=ja-JP strip_lang_tags=true att_context_size="[56,13]" cuda=-1 batch_size=1
```

## Phase 3 に向けたメモ

- **CUDA Graphs はすでに条件分岐で無効化される**。CUDA非搭載時に
  `label_looping_base:143 No conditional node support for Cuda. Cuda graphs with while loops are disabled` が出る。
  ストリーミングスクリプトの `use_cuda_graphs` も既定 `False`。ROCmでこの分岐が正しくfalse側に倒れるかが確認ポイント
- RNNT lossは `warprnnt_numba` がロード時に初期化されるが、**推論(デコード)では呼ばれない**
  — CPU環境でも問題なく完走しているため、Numba CUDA依存は学習時のみと確認できた
- cache-awareモデルは `compute_dtype != float32` が明示的に `NotImplementedError`。
  **ROCm版でもfloat32固定**(fp16/bf16での高速化は不可)

## 既知の上流バグ(回避済み)

ストリーミングスクリプトに `audio_file=`(単一ファイル)を渡すと、転写結果を表示した直後に
`UnboundLocalError: cannot access local variable 'all_refs_text'` で落ちる。
`dataset_manifest=` を使えば発生しない。Phase 1以降はmanifest経由で統一する。

なお同スクリプトが出力する `WER% of streaming mode: 100.0` は、日本語を単語区切りWERで測っているため無意味。
モデルカードどおり日本語はCERで見るべきだが、Phase 2は人間判定なので実害なし。
