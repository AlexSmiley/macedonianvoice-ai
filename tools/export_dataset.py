"""Build a TTS training set from human-reviewed segments only.

Reads manifests written by prepare_audio.py / transcribe.py (and edited with review_app.py),
keeps segments with "reviewed": true and a transcript, and writes one of two formats.

--format lists (default): pipe-separated lists in the LJSpeech/VITS style,

    audio_path|text|stressed_text|ipa

--format piper: a folder ready for Piper training with phoneme_type "text":

    wavs/<clip>.wav           copies of the clips
    metadata.csv              <clip>.wav|<phonemes from this project's front-end>
    metadata_val.csv          the same for held-out recordings (for listening tests)
    transcripts.tsv           clip, original text, stressed text (for humans)

Training and validation are split by source recording, never by clip, so the
validation set measures generalisation to unseen recordings. --speaker keeps only
segments labelled with that speaker (the reviewer's label, else the automatic one),
so one voice is never mixed with another.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from linguistics import annotate, foreign_letters, suspect_words, to_ipa, to_piper_phonemes  # noqa: E402


def segments(manifest_path, speakers=None):
    """Yield (source, audio path, text) for reviewed segments, optionally of the given speakers."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in data["segments"]:
        text = (item.get("text") or "").strip()
        if not item.get("reviewed") or not text or "|" in text:
            continue
        # The review tool marks rejected clips as reviewed too: only approved ones are training data.
        if item.get("review_status", "approved") != "approved":
            continue
        if speakers and (item.get("speaker") or item.get("speaker_auto") or "") not in speakers:
            continue
        foreign = foreign_letters(text)
        if foreign:
            # A reviewed transcript must still be Macedonian-only: one ћ or ъ teaches the model a foreign sound.
            letters = ", ".join(f"{c} ({why})" for c, why in foreign)
            raise ValueError(f"{item['audio']}: non-Macedonian letters in reviewed text: {letters}")
        suspects = suspect_words(text)
        if suspects:
            words = ", ".join(f"{w} -> {std} ({why})" for w, std, why in suspects)
            raise ValueError(f"{item['audio']}: Serbian, Bulgarian or non-standard words in reviewed text: {words}")
        audio = (manifest_path.parent / item["audio"]).resolve()
        source = item.get("source") or manifest_path.stem.split(".")[0]
        yield source, audio, text


def rows(manifest_path):
    """Lines of the "lists" format, with their source recording."""
    for source, audio, text in segments(manifest_path):
        yield source, f"{audio}|{text}|{annotate(text)}|{to_ipa(text)}"


def write_piper(out, train, val):
    wavs = out / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)
    human = ["clip\ttext\tstressed"]
    for name, items in (("metadata.csv", train), ("metadata_val.csv", val)):
        lines = []
        for _, audio, text in items:
            shutil.copy2(audio, wavs / audio.name)
            lines.append(f"{audio.name}|{to_piper_phonemes(text)}")
            human.append(f"{audio.name}\t{text}\t{annotate(text)}")
        (out / name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (out / "transcripts.tsv").write_text("\n".join(human) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("manifests", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-sources", nargs="*", default=[], help="source file names held out for validation")
    p.add_argument("--format", choices=["lists", "piper"], default="lists")
    p.add_argument("--speaker", nargs="*", default=[], help="keep only segments of these speaker labels")
    a = p.parse_args(argv)

    # Compare recording names without extensions: older manifests store "reference05", newer "reference05.wav".
    held_out = {Path(name).stem for name in a.val_sources}
    train, val, sources = [], [], set()
    for manifest in a.manifests:
        for source, audio, text in segments(manifest, set(a.speaker)):
            sources.add(Path(source).stem)
            (val if Path(source).stem in held_out else train).append((source, audio, text))
    unknown = held_out - sources
    if unknown:
        p.error(f"validation sources with no reviewed segments: {', '.join(sorted(unknown))}")
    if not train:
        p.error("no reviewed segments: set \"reviewed\": true on corrected segments first")

    a.out.mkdir(parents=True, exist_ok=True)
    if a.format == "piper":
        write_piper(a.out, train, val)
    else:
        line = lambda item: f"{item[1]}|{item[2]}|{annotate(item[2])}|{to_ipa(item[2])}"  # noqa: E731
        (a.out / "train.txt").write_text("\n".join(map(line, train)) + "\n", encoding="utf-8")
        (a.out / "val.txt").write_text("\n".join(map(line, val)) + ("\n" if val else ""), encoding="utf-8")
    minutes = sum(_duration(item[1]) for item in train) / 60
    print(f"train: {len(train)} clips ({minutes:.1f} min), validation: {len(val)} clips, sources: {len(sources)}")


def _duration(path):
    try:
        import soundfile
        return soundfile.info(str(path)).duration
    except Exception:  # duration is only reported, never required
        return 0.0


if __name__ == "__main__":
    main()
