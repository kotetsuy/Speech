#!/usr/bin/env python
"""Measure pure inference time for the Phase 3 speed gate (「こんにちは」<= 0.3s).

The spec asks for the time with the model already loaded and warmed up, so this
skips `model.transcribe()` — that rebuilds a Lhotse dataloader on every call,
which is setup cost, not inference. Instead the audio is loaded onto the device
once and the encoder + RNNT decoding are timed directly, with a CUDA sync around
each iteration. `--also-transcribe` additionally reports the end-to-end
`transcribe()` time for reference.

Usage:
    python benchmark.py --audio-dir ../audio/16k_pad --device cuda --runs 20 --out ../results/bench.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path

MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"


def main() -> None:
    args = _parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    import nemo.collections.asr as nemo_asr

    device = torch.device(args.device)
    model = nemo_asr.models.ASRModel.from_pretrained(MODEL_ID, map_location=args.device)
    model.eval()
    model.to(device)

    prompt_dict = model.cfg.model_defaults.get("prompt_dictionary") or {}
    prompt_id = prompt_dict[args.lang]
    print(f"[setup] device={args.device} target_lang={args.lang} (prompt id {prompt_id})")

    audio_files = sorted(Path(args.audio_dir).glob("*.wav"))
    results = []

    for path in audio_files:
        wav, sr = sf.read(str(path), dtype="float32")
        if sr != 16000:
            raise SystemExit(f"{path} is {sr}Hz, expected 16000Hz")
        signal = torch.from_numpy(np.expand_dims(wav, 0)).to(device)
        length = torch.tensor([wav.shape[0]], dtype=torch.long, device=device)
        prompt_indices = torch.tensor([prompt_id], dtype=torch.long, device=device)

        def one_pass() -> str:
            with torch.inference_mode():
                encoded, encoded_len = model.forward(
                    input_signal=signal, input_signal_length=length, prompt_indices=prompt_indices
                )
                hyps = model.decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len)
            return _text(hyps)

        for _ in range(args.warmup):
            one_pass()
        _sync(torch, device)

        samples = []
        text = ""
        for _ in range(args.runs):
            t0 = time.perf_counter()
            text = one_pass()
            _sync(torch, device)
            samples.append(time.perf_counter() - t0)

        row = {
            "audio": path.name,
            "duration_sec": round(len(wav) / sr, 3),
            "device": args.device,
            "runs": args.runs,
            "median_sec": round(statistics.median(samples), 4),
            "mean_sec": round(statistics.fmean(samples), 4),
            "min_sec": round(min(samples), 4),
            "max_sec": round(max(samples), 4),
            "text": text,
        }
        results.append(row)
        print(
            f"[bench] {path.name:24s} median={row['median_sec']:.4f}s "
            f"min={row['min_sec']:.4f}s max={row['max_sec']:.4f}s  {text}"
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[out] {out}")

    greeting = [r for r in results if "greeting" in r["audio"]]
    if greeting:
        worst = max(r["median_sec"] for r in greeting)
        print(
            f"\n[gate] 「こんにちは」{len(greeting)}音源の中央値の最大: {worst:.4f}s  -> {'PASS' if worst <= 0.3 else 'FAIL'} (<= 0.3s)"
        )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--lang", default="ja-JP")
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default=None)
    return p.parse_args()


def _sync(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _text(hyps) -> str:
    hyp = hyps[0]
    if isinstance(hyp, list):
        hyp = hyp[0]
    return getattr(hyp, "text", hyp)


if __name__ == "__main__":
    main()
