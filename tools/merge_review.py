"""Merge review decisions made in a review package back into the full manifests.

    python tools/merge_review.py private_audio REVIEWED.transcribed.json [...]

A review package (see docs/training.md) holds a subset of the clips as FLAC. Each reviewed segment is
matched to the full manifest by its clip name (the stem, ignoring .flac/.wav), then its text and review
fields are copied over and the language checks are recomputed. Segments the reviewer did not touch
(review_status pending) are left alone. Nothing is approved here that has non-Macedonian letters.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from linguistics import foreign_letters, suspect_words  # noqa: E402

FIELDS = ("text", "review_status", "reviewed", "speaker", "review_note")


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def merge(audio_dir, reviewed_path):
    reviewed = json.loads(Path(reviewed_path).read_text(encoding="utf-8"))
    source = Path(reviewed["statistics"]["source"]).stem
    candidates = list(Path(audio_dir).glob(f"*/{source}.transcribed.json"))
    if len(candidates) != 1:
        raise SystemExit(f"{reviewed_path}: expected one manifest for {source}, found {candidates}")
    target = candidates[0]
    data = json.loads(target.read_text(encoding="utf-8"))
    by_stem = {Path(s["audio"]).stem: s for s in data["segments"]}
    counts = {"merged": 0, "skipped_pending": 0, "refused": 0}
    for seg in reviewed["segments"]:
        status = seg.get("review_status", "pending")
        if status == "pending":
            counts["skipped_pending"] += 1
            continue
        stem = Path(seg["audio"]).stem
        if stem not in by_stem:
            raise SystemExit(f"{reviewed_path}: clip {stem} is not in {target}")
        dest = by_stem[stem]
        for field in FIELDS:
            if field in seg:
                dest[field] = seg[field]
        dest["foreign_letters"] = foreign_letters(dest["text"])
        dest["suspect_words"] = [{"word": w, "standard": s, "reason": r} for w, s, r in suspect_words(dest["text"])]
        if dest["foreign_letters"] and dest.get("reviewed"):
            dest["reviewed"], dest["review_status"] = False, "pending"
            counts["refused"] += 1
        counts["merged"] += 1
    write_json(target, data)
    return target, counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio_dir", type=Path)
    p.add_argument("reviewed", nargs="+", type=Path)
    a = p.parse_args(argv)
    for path in a.reviewed:
        target, counts = merge(a.audio_dir, path)
        print(f"{path.name} -> {target}: {counts}")


if __name__ == "__main__":
    main()
