# Phase 1 記録 — STTテスト(CPU版)

- 実施日: 2026-08-13
- 環境: Phase 0 で構築した CPU 環境(`env-cpu`, Python 3.12.13 / torch 2.13.0+cpu / nemo-toolkit 3.1.0+ef41369156)
- 結果: **27件すべて取得完了**(バッチ9 + ストリーミング160ms 9 + ストリーミング1120ms 9)

## 音声セット

| ソース | ファイル | 元フォーマット | 変換後 |
|---|---|---|---|
| 肉声 | こんにちは肉声 / 山肉声 / 川肉声 | 48kHz mono 16bit, 3.25〜3.50s | 16kHz mono 16bit |
| VOICEVOX ずんだもん | こんにちはずんだもん / 山ずんだもん / 川ずんだもん | 24kHz mono, 1.06〜2.45s | 16kHz mono 16bit |
| VOICEVOX 波音リツ | こんにちは波音リツ / 山波音リツ / 川波音リツ | 24kHz mono, 0.85〜2.15s | 16kHz mono 16bit |

- 変換: `scripts/prepare_audio.py`(ffmpeg soxr precision=28)
- 保存先: 原本 `audio/raw/`、16kHz変換後 `audio/16k/`、末尾パディング済み `audio/16k_pad/`(**推論に使ったのはこれ**)

### 末尾無音パディング(前処理の必須項目)

VOICEVOX 出力は末尾無音が **0.10〜0.17秒** しかなく、cache-aware ストリーミングが発話終端の右context を
取れずに**文末の助詞を落とす**。実測:

| 音源 | 末尾無音 |
|---|---|
| human_mountain | 0.812s |
| zundamon_mountain | 0.105s |
| ritsu_mountain | 0.169s |

パディング無しでの脱落例(いずれも末尾の「は」が消える):

- `ritsu_mountain` 160ms / 1120ms → 「日本で二番目に高い山」
- `zundamon_river` 160ms → 「日本で一番長い川」

**末尾に0.5秒の無音を付加すると3件とも解消**(`ffmpeg -af apad=pad_dur=0.5`)。肉声は元々0.81秒あるため影響なし。

## 結果(全27件)

| 音源 | 原文 | バッチ | Streaming 160ms | Streaming 1120ms |
|---|---|---|---|---|
| human_greeting | こんにちは | ✅ | ✅ | ✅ |
| human_mountain | 日本で二番目に高い山は | ✅ | ✅ | ✅ |
| human_river | 日本で一番長い川は | ✅ | ✅ | ✅ |
| zundamon_greeting | こんにちは | ✅ | ✅ | ✅ |
| zundamon_mountain | 日本で二番目に高い山は | ✅ | ✅ | ✅ |
| zundamon_river | 日本で一番長い川は | ✅ | ✅ | ✅ |
| ritsu_greeting | こんにちは | ✅ | ✅ | ✅ |
| ritsu_mountain | 日本で二番目に高い山は | ✅ | ✅ | ✅ |
| **ritsu_river** | 日本で一番長い川は | ⚠️ 一本で一番長い川は | ⚠️ みっとんで一番長い川は | ✅ |

**25/27 が原文と完全一致。** 不一致2件はいずれも `ritsu_river`(波音リツ「日本で一番長い川は」)の
冒頭「日本で」の誤認識。同話者の `ritsu_mountain` では「日本で」を正しく認識できているため、
当該音源の読み上げ(発音・アクセント)に起因する可能性が高い。1120ms チャンクでは正解しており、
右context が長いほど有利という cache-aware の挙動と整合する。

判定用一覧: `results/phase2_review.md`

## CPU推論時間(参考値・Phase 3の比較基準)

ウォームアップ後、1音源ずつ `batch_size=1` で計測(単発計測のためばらつきあり):

| 音源 | 時間 |
|---|---|
| human_greeting | 0.460s |
| ritsu_greeting | 0.489s |
| zundamon_greeting | 0.390s |
| human_mountain | 0.521s |
| ritsu_mountain | 0.475s |
| zundamon_mountain | 1.085s |
| human_river | 1.270s |
| ritsu_river | 0.525s |
| zundamon_river | 0.441s |

「こんにちは」3音源の中央値は **約0.46秒**。Phase 3 の合格ライン(ROCmで0.3秒以下)には
CPU比で **1.5倍以上の高速化**が必要。

なお 1.0秒超の外れ値が2件あり単発計測のばらつきが大きいため、**Phase 3 では複数回計測して中央値で判定する**こと。

## 再現手順

```bash
cd ~/nemo-rocm-verify

# 1. 16kHz mono へ変換
env-cpu/.venv/bin/python scripts/prepare_audio.py \
  --in-dir audio/raw --out-dir audio/16k --map audio/raw/namemap.tsv

# 2. 末尾0.5秒パディング
mkdir -p audio/16k_pad
for f in audio/16k/*.wav; do
  ffmpeg -hide_banner -loglevel error -y -i "$f" -af "apad=pad_dur=0.5" \
    -ac 1 -ar 16000 -sample_fmt s16 "audio/16k_pad/$(basename "$f")"
done

# 3. manifest 生成
env-cpu/.venv/bin/python scripts/make_manifest.py \
  --audio-dir audio/16k_pad --out audio/phase1_pad.json

# 4. バッチ推論
env-cpu/.venv/bin/python scripts/transcribe_batch.py \
  --audio-dir audio/16k_pad --lang ja-JP --device cpu --out results/phase1_pad_batch.jsonl

# 5. ストリーミング推論(160ms / 1120ms)
cd <NeMo Speech repo>
for ctx in "56,1" "56,13"; do
  tag=$(echo $ctx | tr ',' '_')
  ~/nemo-rocm-verify/env-cpu/.venv/bin/python \
    examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
    pretrained_name=nvidia/nemotron-3.5-asr-streaming-0.6b \
    dataset_manifest=~/nemo-rocm-verify/audio/phase1_pad.json \
    output_path=~/nemo-rocm-verify/results/stream_pad_${tag} \
    target_lang=ja-JP strip_lang_tags=true att_context_size="[$ctx]" cuda=-1 batch_size=1
done

# 6. 判定用一覧の生成
cd ~/nemo-rocm-verify
env-cpu/.venv/bin/python scripts/build_review_table.py \
  --manifest audio/phase1_pad.json --batch results/phase1_pad_batch.jsonl \
  --stream 160ms=results/stream_pad_56_1 1120ms=results/stream_pad_56_13 \
  --out results/phase2_review.md
```

## 注意点

- ストリーミングスクリプトの `output_path` は**ファイルではなくディレクトリ**として扱われ、
  中に `streaming_out_<model>_<manifest>.json` が作られる
- そのJSONは `pred_text` / `text` / `wer` のみを持ち、**ファイル名を含まない**。manifest の順序で対応付ける必要がある
  (`scripts/build_review_table.py` がその対応付けを行う)
- 出力される `WER%` は日本語を単語区切りで測るため無意味(モデルカードどおり日本語はCERで見るべき)
