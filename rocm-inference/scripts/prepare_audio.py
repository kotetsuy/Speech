#!/usr/bin/env python
"""Normalize evaluation audio to the model's input spec: 16kHz / mono / 16-bit WAV.

Handles both the 48kHz human recordings and the 24kHz VOICEVOX output.
Resampling uses ffmpeg's soxr (high quality) rather than the default resampler.

Usage:
    python prepare_audio.py --in-dir ../audio/raw --out-dir ../audio/16k
    python prepare_audio.py --in-dir ../audio/raw --out-dir ../audio/16k --map map.tsv
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TARGET_RATE = 16000


def main() -> None:
    args = _parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rename = _load_map(args.map) if args.map else {}

    rows = []
    for src in sorted(in_dir.iterdir()):
        if src.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            continue
        dst = out_dir / f"{rename.get(src.name, src.stem)}.wav"
        before = _probe(src)
        _convert(src, dst)
        after = _probe(dst)
        rows.append({"src": src.name, "dst": dst.name, "before": before, "after": after})
        print(
            f"{src.name}  ->  {dst.name}   "
            f"{before['sample_rate']}Hz/{before['channels']}ch/{before['duration']:.2f}s"
            f"  ->  {after['sample_rate']}Hz/{after['channels']}ch/{after['duration']:.2f}s"
        )

    if not rows:
        raise SystemExit(f"no audio files found in {in_dir}")

    report = out_dir / "conversion_report.json"
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(rows)} file(s) converted; report -> {report}")

    bad = [r for r in rows if r["after"]["sample_rate"] != TARGET_RATE or r["after"]["channels"] != 1]
    if bad:
        print(f"WARNING: {len(bad)} file(s) did not reach 16kHz mono", file=sys.stderr)
        raise SystemExit(1)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", required=True, help="directory of source audio")
    p.add_argument("--out-dir", required=True, help="directory for 16kHz mono WAV output")
    p.add_argument("--map", default=None, help="optional TSV: <source filename>\\t<output stem>")
    return p.parse_args()


def _load_map(path: str) -> dict:
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        src, dst = line.split("\t")
        mapping[src.strip()] = dst.strip()
    return mapping


def _convert(src: Path, dst: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-af",
            f"aresample=resampler=soxr:precision=28:out_sample_rate={TARGET_RATE}",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def _probe(path: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-hide_banner",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    return {
        "sample_rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
        "duration": float(data["format"]["duration"]),
    }


if __name__ == "__main__":
    main()
