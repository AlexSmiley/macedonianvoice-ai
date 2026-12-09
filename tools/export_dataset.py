"""Build a TTS training list from human-reviewed segments only.

Reads manifests written by prepare_audio.py / transcribe.py, keeps segments with
"reviewed": true and a transcript, and writes pipe-separated lists in the
LJSpeech/VITS style:

    audio_path|text|stressed_text|ipa

Training and validation are split by source recording, never by clip, so the
validation set measures generalisation to unseen recordings.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from linguistics import annotate, foreign_letters, to_ipa  # noqa: E402


def rows(manifest_path):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in data["segments"]:
        text = (item.get("text") or "").strip()
        if not item.get("reviewed") or not text or "|" in text:
            continue
        foreign = foreign_letters(text)
        if foreign:
            # A reviewed transcript must still be Macedonian-only: one ћ or ъ teaches the model a foreign sound.
            letters = ", ".join(f"{c} ({why})" for c, why in foreign)
            raise ValueError(f"{item['audio']}: non-Macedonian letters in reviewed text: {letters}")
        audio = (manifest_path.parent / item["audio"]).resolve()
        source = item.get("source") or manifest_path.stem.split(".")[0]
        yield source, f"{audio}|{text}|{annotate(text)}|{to_ipa(text)}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("manifests", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-sources", nargs="*", default=[], help="source file names held out for validation")
    a = p.parse_args(argv)

    # Compare recording names without extensions: older manifests store "reference05", newer "reference05.wav".
    held_out = {Path(name).stem for name in a.val_sources}
    train, val, sources = [], [], set()
    for manifest in a.manifests:
        for source, line in rows(manifest):
            sources.add(Path(source).stem)
            (val if Path(source).stem in held_out else train).append(line)
    unknown = held_out - sources
    if unknown:
        p.error(f"validation sources with no reviewed segments: {', '.join(sorted(unknown))}")
    if not train:
        p.error("no reviewed segments: set \"reviewed\": true on corrected segments first")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (a.out / "val.txt").write_text("\n".join(val) + ("\n" if val else ""), encoding="utf-8")
    print(f"train: {len(train)} clips, validation: {len(val)} clips, sources: {len(sources)}")


if __name__ == "__main__":
    main()
