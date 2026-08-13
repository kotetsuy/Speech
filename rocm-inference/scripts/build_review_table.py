#!/usr/bin/env python
"""Collate batch + streaming results into the Phase 2 human-review table.

Phase 2 is judged by eye, so this prints every hypothesis next to the原文 and
flags exact mismatches — the flag is a reading aid, not the pass/fail criterion.

Usage:
    python build_review_table.py --manifest ../audio/phase1.json \
        --batch ../results/phase1_batch.jsonl \
        --stream 160ms=../results/stream_56_1 1120ms=../results/stream_56_13 \
        --out ../results/phase2_review.md
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    args = _parse_args()

    manifest = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    order = [Path(e["audio_filepath"]).stem for e in manifest]
    refs = {Path(e["audio_filepath"]).stem: e for e in manifest}

    columns = {"バッチ": _load_batch(args.batch)}
    for spec in args.stream:
        label, _, path = spec.partition("=")
        columns[f"Streaming {label}"] = _load_stream(path, order)

    lines = [
        "# Phase 2 品質判定用 一覧",
        "",
        f"- 音源数: {len(order)} / 9",
        f"- 判定モード数: {len(columns)}(合計 {len(order) * len(columns)} 件)",
        "- 判定は人手による目視による。✅/⚠️ は原文との完全一致かどうかの機械的な目印にすぎない",
        "",
    ]

    mismatches = []
    for stem in order:
        entry = refs[stem]
        lines += [
            f"## {stem}",
            "",
            f"- ソース: {entry['source']}",
            f"- 原文: **{entry['text']}**",
            f"- 長さ: {entry['duration']:.2f}s",
            "",
            "| モード | 認識結果 | 完全一致 |",
            "|---|---|---|",
        ]
        for label, table in columns.items():
            hyp = table.get(stem)
            if hyp is None:
                lines.append(f"| {label} | (結果なし) | — |")
                continue
            ok = hyp == entry["text"]
            if not ok:
                mismatches.append((stem, label, entry["text"], hyp))
            lines.append(f"| {label} | {hyp} | {'✅' if ok else '⚠️'} |")
        lines.append("")

    lines += ["## 原文と差異があったもの", ""]
    if mismatches:
        lines += ["| 音源 | モード | 原文 | 認識結果 |", "|---|---|---|---|"]
        lines += [f"| {s} | {m} | {r} | {h} |" for s, m, r, h in mismatches]
    else:
        lines.append("なし(全件で原文と完全一致)")
    lines.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    total = len(order) * len(columns)
    print(f"wrote {out}")
    print(f"{total - len(mismatches)}/{total} 件が原文と完全一致")
    for s, m, r, h in mismatches:
        print(f"  DIFF {s} [{m}]  ref={r}  hyp={h}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--batch", required=True, help="JSONL from transcribe_batch.py")
    p.add_argument("--stream", nargs="+", default=[], help="LABEL=<output_path dir of the streaming script>")
    p.add_argument("--out", required=True)
    return p.parse_args()


def _load_batch(path: str) -> dict:
    table = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            table[Path(row["audio_filepath"]).stem] = row["text"]
    return table


def _load_stream(path: str, order: list) -> dict:
    """The streaming script writes pred_text rows in manifest order, without filenames."""
    directory = Path(path)
    files = sorted(directory.glob("*.json")) if directory.is_dir() else [directory]
    if not files:
        raise SystemExit(f"no streaming output found under {directory}")
    rows = [json.loads(l) for l in files[0].read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(rows) != len(order):
        raise SystemExit(f"{files[0]}: {len(rows)} rows but manifest has {len(order)}")
    return {stem: row["pred_text"] for stem, row in zip(order, rows)}


if __name__ == "__main__":
    main()
