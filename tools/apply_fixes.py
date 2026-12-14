"""Re-apply reviewed spelling fixes to manifests after a merge.

Usage: python tools/apply_fixes.py private_audio/text_fixes.tsv private_audio/*/*.transcribed.json
The TSV has: clip stem, old text, new text. Lines starting with # are ignored.
Also: "clip<TAB>REJECT<TAB>note" marks a clip rejected.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linguistics import foreign_letters, suspect_words  # noqa: E402


def main(fixes_path, manifests):
    fixes = []
    for line in Path(fixes_path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            stem, old, new = line.split("\t")
            fixes.append((stem, old, new))
    used = set()
    for m in manifests:
        data = json.loads(Path(m).read_text(encoding="utf-8"))
        changed = False
        for seg in data["segments"]:
            stem = Path(seg["audio"]).stem
            for i, (fstem, old, new) in enumerate(fixes):
                if fstem != stem:
                    continue
                if old == "REJECT":
                    used.add(i)
                    if seg.get("review_status") != "rejected":
                        seg["review_status"], seg["review_note"] = "rejected", new
                        changed = True
                elif old in seg["text"]:
                    seg["text"] = seg["text"].replace(old, new)
                    used.add(i)
                    changed = True
                elif new in seg["text"]:
                    used.add(i)
            if changed:
                seg["foreign_letters"] = foreign_letters(seg["text"])
                seg["suspect_words"] = [
                    {"word": w, "standard": s, "reason": r} for w, s, r in suspect_words(seg["text"])
                ]
        if changed:
            Path(m).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, f in enumerate(fixes):
        if i not in used:
            print("not applied:", *f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
