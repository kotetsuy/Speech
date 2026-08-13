#!/usr/bin/env python
"""Offline (batch) transcription with nemotron-3.5-asr-streaming-0.6b.

Language-ID prompt conditioning: the model's prompt_dictionary key for Japanese
is ``ja-JP`` (a bare ``ja`` is rejected).

Passing bare audio paths to ``model.transcribe(target_lang=...)`` does NOT work:
the dataset resolves the prompt from ``cut.supervisions[0].language`` (manifest
field ``lang``), which is None for a synthesized path-only manifest, and its
``default_prompt_mode`` is ``unified`` — i.e. it would pick the language-agnostic
``auto`` prompt for a random ~50% of samples even when the language is known.
So we build our own manifest carrying both ``lang`` and ``prompt_mode: langID``
(extra manifest keys land in ``cut.custom``, which is where the dataset reads
the per-cut prompt mode from). That forces the requested language on every cut.

Usage:
    python transcribe_batch.py --audio a.wav b.wav --lang ja-JP --out results.jsonl
    python transcribe_batch.py --audio-dir ../audio --device cpu
"""

import argparse
import json
import re
import shutil
import tempfile
import time
import wave
from pathlib import Path

MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
# The model appends a "<xx-XX>" tag after the terminal punctuation.
LANG_TAG_RE = re.compile(r"\s*<[a-z]{2}-[A-Z]{2}>")


def main() -> None:
    args = _parse_args()

    import torch
    import nemo.collections.asr as nemo_asr

    audio_files = _collect_audio(args)
    if not audio_files:
        raise SystemExit("no audio files given")

    t0 = time.perf_counter()
    model = nemo_asr.models.ASRModel.from_pretrained(MODEL_ID, map_location=args.device)
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"[load] {type(model).__name__} on {args.device} in {load_s:.1f}s")

    _assert_lang_supported(model, args.lang)

    tmpdir = Path(tempfile.mkdtemp(prefix="nemo_verify_"))

    def run(path: str) -> tuple:
        manifest = _write_manifest(tmpdir, path, args.lang)
        t0 = time.perf_counter()
        with torch.inference_mode():
            hyps = model.transcribe(audio=[manifest], batch_size=1, target_lang=args.lang, verbose=False)
        elapsed = time.perf_counter() - t0
        text = _extract_text(hyps)
        if args.strip_lang_tags:
            text = LANG_TAG_RE.sub("", text).strip()
        return elapsed, text

    # Warm-up so that the reported time is pure inference (仕様書 Phase 3 の速度判定条件).
    if args.warmup:
        run(audio_files[0])

    results = []
    for path in audio_files:
        elapsed, text = run(path)
        results.append(
            {
                "audio_filepath": path,
                "mode": "batch",
                "target_lang": args.lang,
                "device": args.device,
                "infer_sec": round(elapsed, 4),
                "text": text,
            }
        )
        print(f"[batch] {elapsed:7.3f}s  {Path(path).name}: {text}")

    shutil.rmtree(tmpdir, ignore_errors=True)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[out] wrote {len(results)} rows to {out}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio", nargs="*", default=[], help="audio file paths (16kHz mono WAV)")
    p.add_argument("--audio-dir", default=None, help="directory of *.wav to transcribe")
    p.add_argument("--lang", default="ja-JP", help="prompt_dictionary key, e.g. ja-JP / en-US / auto")
    p.add_argument("--device", default="cpu", help="cpu or cuda (ROCm also reports as cuda)")
    p.add_argument("--out", default=None, help="write results as JSONL here")
    p.add_argument("--no-warmup", dest="warmup", action="store_false", help="skip the warm-up pass")
    p.add_argument(
        "--keep-lang-tags",
        dest="strip_lang_tags",
        action="store_false",
        help="keep the trailing <xx-XX> tag instead of stripping it",
    )
    return p.parse_args()


def _collect_audio(args: argparse.Namespace) -> list:
    files = [str(Path(a).resolve()) for a in args.audio]
    if args.audio_dir:
        files += [str(p.resolve()) for p in sorted(Path(args.audio_dir).glob("*.wav"))]
    return files


def _assert_lang_supported(model, lang: str) -> None:
    prompt_dict = model.cfg.model_defaults.get("prompt_dictionary") or {}
    if lang not in prompt_dict:
        raise SystemExit(f"unknown target_lang {lang!r}; available: {sorted(prompt_dict)}")
    print(f"[lang] target_lang={lang} -> prompt id {prompt_dict[lang]}")


def _write_manifest(tmpdir: Path, audio_path: str, lang: str) -> str:
    """One-line manifest forcing the language prompt for this utterance."""
    with wave.open(audio_path, "rb") as w:
        duration = w.getnframes() / w.getframerate()
    manifest = tmpdir / "manifest.json"
    entry = {
        "audio_filepath": audio_path,
        "duration": duration,
        "text": "",
        "lang": lang,  # -> cut.supervisions[0].language
        "prompt_mode": "langID",  # -> cut.custom["prompt_mode"], never sample `auto`
    }
    manifest.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(manifest)


def _extract_text(hyps) -> str:
    hyp = hyps[0]
    if isinstance(hyp, list):  # some models return (best, all-candidates)
        hyp = hyp[0]
    return getattr(hyp, "text", hyp)


if __name__ == "__main__":
    main()
