#!/usr/bin/env python
"""Build the Phase 1 evaluation manifest from the 16kHz audio directory.

File names must be ``<source>_<sentence>.wav`` where source is one of
human / zundamon / ritsu and sentence is one of greeting / mountain / river.
The reference text and source label are attached so that Phase 2's review
table can line the hypotheses up against the原文.

Usage:
    python make_manifest.py --audio-dir ../audio/16k --out ../audio/phase1.json
"""

import argparse
import json
import wave
from pathlib import Path

SENTENCES = {
    "greeting": "こんにちは",
    "mountain": "日本で二番目に高い山は",
    "river": "日本で一番長い川は",
}
SOURCES = {
    "human": "肉声",
    "zundamon": "VOICEVOX ずんだもん",
    "ritsu": "VOICEVOX 波音リツ",
}


def main() -> None:
    args = _parse_args()
    audio_dir = Path(args.audio_dir).resolve()
    out = Path(args.out).resolve()

    entries = []
    for wav in sorted(audio_dir.glob("*.wav")):
        source, sentence = _split_stem(wav.stem)
        entries.append(
            {
                "audio_filepath": str(wav),
                "duration": _duration(wav),
                "text": SENTENCES[sentence],
                "lang": "ja-JP",  # -> cut.supervisions[0].language
                "prompt_mode": "langID",  # -> cut.custom, forces the language prompt
                "source": SOURCES[source],
                "sentence_id": sentence,
            }
        )

    if not entries:
        raise SystemExit(f"no wav files in {audio_dir}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    missing = {f"{s}_{t}" for s in SOURCES for t in SENTENCES} - {
        f"{_split_stem(Path(e['audio_filepath']).stem)[0]}_{e['sentence_id']}" for e in entries
    }
    print(f"wrote {len(entries)} entries -> {out}")
    if missing:
        print(f"NOTE: {len(missing)} of 9 still missing: {', '.join(sorted(missing))}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def _split_stem(stem: str) -> tuple:
    source, _, sentence = stem.partition("_")
    if source not in SOURCES or sentence not in SENTENCES:
        raise SystemExit(f"unexpected filename {stem!r}; expected <{'|'.join(SOURCES)}>_<{'|'.join(SENTENCES)}>")
    return source, sentence


def _duration(wav: Path) -> float:
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / w.getframerate()


if __name__ == "__main__":
    main()
