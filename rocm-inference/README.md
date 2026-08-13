# NeMo Speech on AMD ROCm — inference only

Running `nvidia/nemotron-3.5-asr-streaming-0.6b` (Cache-Aware FastConformer-RNNT with
language-ID prompt) on an AMD Ryzen AI MAX+ 395 / Radeon 8060S (**gfx1151**, Strix Halo)
under ROCm.

**Status: working.** Batch and cache-aware streaming inference both produce output
identical to a CPU run, at ~3.2x CPU speed. One upstream change was required
(see [The patch](#the-patch) — four lines).

> ⚠️ **Inference only, and not officially supported.** NVIDIA does not support NeMo on
> ROCm. Training is out of scope here (see [Limitations](#limitations)). This branch
> exists to record what a port takes; it is not a supported configuration.

- Base: `NVIDIA-NeMo/Speech` @ `ef41369156bd4998a707ab1078c61dfc97410a7d`
  (nemo-toolkit 3.1.0.dev, 96 commits after tag `v3.0.0`)
- Validated: 2026-08-13

## Results

| | CPU | ROCm (gfx1151) |
|---|---|---|
| Batch (offline) transcription | ✅ | ✅ |
| Cache-aware streaming, 160ms chunks (`att_context_size=[56,1]`) | ✅ | ✅ |
| Cache-aware streaming, 1120ms chunks (`att_context_size=[56,13]`) | ✅ | ✅ |
| Output agreement | — | **27/27 identical to CPU** |
| Median pure inference, 1.35–4.00s Japanese utterances | 0.170–0.284s | **0.052–0.086s** |
| Speedup vs CPU | 1.0x | **~3.2x** |

Full numbers: [`docs/PHASE3.md`](docs/PHASE3.md). Raw transcripts:
[`docs/results_cpu.md`](docs/results_cpu.md) / [`docs/results_rocm.md`](docs/results_rocm.md).

## The patch

One file: [`nemo/core/utils/cuda_python_utils.py`](../nemo/core/utils/cuda_python_utils.py).

```python
 if not torch.cuda.is_available():
     raise EnvironmentError("CUDA is not available")

+    if torch.version.hip is not None:
+        raise EnvironmentError("CUDA graphs with conditional nodes are not supported on ROCm/HIP")
```

**Why.** On a ROCm build of PyTorch, `torch.cuda.is_available()` returns `True` — the HIP
runtime presents itself through the CUDA API surface. So the existing CPU-only guard is
skipped, and `check_cuda_python_cuda_graphs_conditional_nodes_supported()` goes on to call
into `cuda-python`, which tries to `dlopen libcuda.so.1`. There is no CUDA driver on an AMD
box, so it raises a bare `RuntimeError`.

The caller, `label_looping_base.maybe_enable_cuda_graphs()`, catches only
`(ImportError, ModuleNotFoundError, EnvironmentError)`. `RuntimeError` propagates out of the
decoder constructor and takes the whole model down at load time:

```
[NeMo E] Model instantiation failed!
    Target class: nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt
    Error(s): Failed to dlopen libcuda.so.1
TypeError: Can't instantiate abstract class ASRModel without an implementation for
abstract methods 'setup_training_data', 'setup_validation_data'
```

(That trailing `TypeError` is a red herring — it is what surfaces after the concrete class
fails to construct.)

Reporting the unsupported environment as `EnvironmentError` puts ROCm on the same fallback
path that CPU-only machines already use. Regression test:
[`tests/core/test_cuda_python_utils.py`](../tests/core/test_cuda_python_utils.py).

Nothing else needed changing.

## What did *not* need porting

The usual suspects turned out not to apply to this model's inference path.

- **CUDA Graphs are not fully disabled.** Only the `full_graph` mode, which needs CUDA
  graph *conditional nodes*, is unavailable. Decoding runs in `no_while_loops` mode —
  PyTorch while loops plus partial graphs, which HIP supports. That is part of why ROCm
  still lands ~3.2x ahead of CPU.
- **Flash Attention is not involved.** The encoder uses `self_attention_model: rel_pos`
  (relative positional encoding). There is no `flash_attn` import anywhere under
  `nemo/collections/asr/`.
- **The Numba-CUDA RNNT loss (`warprnnt_numba`) is never called.** It is constructed at
  model load time and used only for training. Confirmed by the CPU run, which completes
  with the same construction happening.
- Other `torch.cuda.CUDAGraph` / `cuda.bindings` users — `streaming_encoder_cuda_graphs.py`
  (opt-in via `use_cuda_graphs=True`, default off), `ctc_batched_beam_decoding.py` and
  `rnnt_malsd_batched_computer.py` (beam search; this model decodes with `greedy_batch`) —
  are not on this path.

## Setup

Tested on Ubuntu 26.04 LTS, ROCm 7.14.0 at `/opt/rocm`, Python 3.12.

> **Do not set `HSA_OVERRIDE_GFX_VERSION`.** On a native gfx1151 ROCm install, overriding
> the architecture breaks it. The wheels below are built for gfx1151 directly.

```bash
git clone -b rocm-inference https://github.com/kotetsuy/Speech.git
cd Speech/rocm-inference/env-rocm
uv venv --python 3.12
uv sync
```

Verify the GPU is visible:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.9.1+rocm7.13.0 True Radeon 8060S Graphics
```

### Two things about the dependency resolution

Both are encoded in [`env-rocm/pyproject.toml`](env-rocm/pyproject.toml); they are called
out here because neither failure mode is self-explanatory.

1. **Use the gfx1151-specific wheel index**, `https://repo.amd.com/rocm/whl/gfx1151/`.
   The multi-arch ROCm wheels install fine but fail at runtime on this GPU with
   `hipErrorInvalidImage` / `kpack_load_code_object failed with error: 13`.

2. **`index-strategy = "unsafe-best-match"` is required.** `torch==2.9.1+rocm7.13.0`
   depends on `rocm[libraries]==7.13.0`, whose sdist exists only on the AMD index. With
   uv's default first-index strategy the resolver looks on PyPI and gives up:

   ```
   Because there is no version of rocm[libraries]==7.13.0 and torch==2.9.1+rocm7.13.0
   depends on rocm[libraries]==7.13.0, we can conclude that torch cannot be used.
   ```

`environments = ["sys_platform == 'linux'"]` is also set, which drops NeMo's own
darwin / cu12 / cu13 torch index entries from the solve — without it they collide with the
ROCm index pin.

A matching CPU-only environment is in [`env-cpu/`](env-cpu/pyproject.toml), used to produce
the reference transcripts.

## Running inference

Japanese is selected with the prompt key **`ja-JP`** (prompt id 10). A bare `ja` is not in
the model's `prompt_dictionary` and is rejected.

```bash
# Batch / offline
rocm-inference/env-rocm/.venv/bin/python rocm-inference/scripts/transcribe_batch.py \
  --audio-dir <16kHz mono wav dir> --lang ja-JP --device cuda --out results.jsonl

# Cache-aware streaming — 160ms chunks
python examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py \
  pretrained_name=nvidia/nemotron-3.5-asr-streaming-0.6b \
  dataset_manifest=<manifest.json> output_path=<out dir> \
  target_lang=ja-JP strip_lang_tags=true att_context_size="[56,1]" cuda=0 batch_size=1
```

`att_context_size = [left, right]` counts 80ms frames, so chunk length is
`(right + 1) × 80ms`: `[56,1]` → 160ms, `[56,13]` → 1120ms.

### Scripts

| Script | Purpose |
|---|---|
| [`scripts/prepare_audio.py`](scripts/prepare_audio.py) | Normalize any input to 16kHz / mono / 16-bit WAV (ffmpeg soxr) |
| [`scripts/make_manifest.py`](scripts/make_manifest.py) | Build the evaluation manifest with `lang` and `prompt_mode` set |
| [`scripts/transcribe_batch.py`](scripts/transcribe_batch.py) | Offline transcription with forced language prompt |
| [`scripts/benchmark.py`](scripts/benchmark.py) | Pure inference timing (encoder + RNNT decode, CUDA-synced) |
| [`scripts/build_review_table.py`](scripts/build_review_table.py) | Collate batch + streaming results for review |

## Gotchas

These are not ROCm-specific — they cost time during this validation and are worth knowing.

**`model.transcribe(audio=[path], target_lang=...)` does not force the language.** The
prompt is resolved from `cut.supervisions[0].language`, i.e. the manifest's `lang` field.
Pass bare audio paths and there is no `lang`, so you get
`ValueError: Unknown prompt key: 'None'`. Worse, `_setup_transcribe_dataloader` never sets
`default_prompt_mode`, so the default `unified` applies and roughly **half the samples get
the language-agnostic `auto` prompt even when the language is known** (see
`_get_prompt_index_for_cut` in `nemo/collections/asr/data/audio_to_text_lhotse_prompt_index.py`).
`scripts/transcribe_batch.py` works around this without patching NeMo, by writing a manifest
with `"lang": "ja-JP"` and `"prompt_mode": "langID"` — extra manifest keys land in
`cut.custom`, which is where the per-cut prompt mode is read from.

**Pad ~0.5s of trailing silence.** Cache-aware streaming needs right context to emit the
final token. VOICEVOX output carries only 0.10–0.17s of trailing silence, and without
padding the sentence-final particle gets dropped (`日本で二番目に高い山は` →
`日本で二番目に高い山`). `ffmpeg -af apad=pad_dur=0.5` fixes it. Human recordings in this
set already had ~0.81s and were unaffected.

**`output_path=` on the streaming script is a directory**, not a file, and the JSON it
writes inside contains only `pred_text` / `text` / `wer` — no filenames. Rows are in
manifest order; `scripts/build_review_table.py` does that pairing.

**`audio_file=` (single file) crashes the streaming script** after printing the transcript,
with `UnboundLocalError: cannot access local variable 'all_refs_text'`. Use
`dataset_manifest=` instead.

**The reported `WER%` is meaningless for Japanese** — it is word-segmented WER. Japanese
should be scored with CER, as the model card notes.

## Limitations

- **Inference only.** Training is not ported and not tested. The Numba-CUDA RNNT loss
  (`warprnnt_numba`), Apex, Transformer Engine and Megatron-core paths are all out of scope.
- **float32 only.** Cache-aware models explicitly raise `NotImplementedError` for
  `compute_dtype != float32`, so fp16/bf16 speedups are unavailable — on any backend.
- **CUDA graph conditional nodes (`full_graph` decoding mode) are unavailable** on ROCm.
  Decoding falls back to `no_while_loops`.
- **Short audio only.** This validation used 1.35–4.00s utterances. Long-form streaming
  cache behaviour and stability were not tested. Note that whisperX on the same machine
  hits `Memory access fault by GPU node-1` on audio longer than ~60s, so long-form ROCm
  behaviour deserves its own check before production use.
- **One GPU, one model.** gfx1151 only; `nvidia/nemotron-3.5-asr-streaming-0.6b` only.
  Other architectures and models are untested.

## Records

Per-phase records of the validation, including the failures along the way:

- [`docs/仕様書.md`](docs/仕様書.md) — the validation spec this work followed (Japanese)
- [`docs/PHASE0.md`](docs/PHASE0.md) — CPU environment build, model load, language prompt
- [`docs/PHASE1.md`](docs/PHASE1.md) — CPU transcription of the 9-source evaluation set
- [`docs/PHASE3.md`](docs/PHASE3.md) — the ROCm port, CUDA dependency survey, benchmarks

Paths inside those documents are from the machine they were produced on.
