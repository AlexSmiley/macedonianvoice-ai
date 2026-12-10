"""First-pass Macedonian transcription. Every segment still needs human review."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from linguistics import foreign_letters, suspect_words  # noqa: E402

# Steers Whisper towards Macedonian spelling (ѓ ќ ѕ љ њ џ ј) and away from Serbian/Bulgarian forms.
MACEDONIAN_PROMPT = "Македонски јазик. Ѓорѓи, ќе дојде, ѕвезда, љубов, коњ, џеб, јас."


def write_json(path, data):
    """Write atomically: a restart mid-write leaves the previous file, never a truncated one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", default="large-v3")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    import librosa
    from faster_whisper import WhisperModel

    data = json.loads(a.manifest.read_text(encoding="utf-8"))
    dest = a.manifest.with_suffix(".transcribed.json")
    if dest.exists() and any(s.get("reviewed") for s in json.loads(dest.read_text(encoding="utf-8"))["segments"]):
        sys.exit(f"{dest} has reviewed segments; refusing to overwrite them. Move it away to re-transcribe.")
    model = WhisperModel(a.model, device=a.device, compute_type="int8" if a.device == "cpu" else "float16")
    # Checkpoint so a restarted machine resumes instead of starting over.
    partial = a.manifest.with_suffix(".partial.json")
    if partial.exists():
        saved = json.loads(partial.read_text(encoding="utf-8"))
        if [s["audio"] for s in saved["segments"]] == [s["audio"] for s in data["segments"]]:
            data = saved
        else:
            print(f"{partial} belongs to an older segmentation; starting over", flush=True)
    flagged = 0
    for done, item in enumerate(data["segments"], start=1):
        if "foreign_letters" in item:  # transcribed before a restart
            flagged += bool(item["foreign_letters"])
            continue
        # Decode with librosa rather than faster-whisper's PyAV reader, which breaks on some PyAV versions.
        audio, _ = librosa.load(str(a.manifest.parent / item["audio"]), sr=16000, mono=True)
        segments, _ = model.transcribe(audio, language="mk",
                                       initial_prompt=MACEDONIAN_PROMPT, word_timestamps=True)
        segments = list(segments)
        item["text"] = " ".join(s.text.strip() for s in segments)
        item["words"] = [{"word": w.word, "start": w.start, "end": w.end} for s in segments for w in (s.words or [])]
        item["foreign_letters"] = [letter for letter, _ in foreign_letters(item["text"])]
        item["suspect_words"] = [{"word": w, "standard": std, "reason": why} for w, std, why in suspect_words(item["text"])]
        flagged += bool(item["foreign_letters"])
        item["reviewed"] = False
        if done % 10 == 0:
            write_json(partial, data)
            print(f"{a.manifest.stem}: {done}/{len(data['segments'])} segments", flush=True)
    write_json(dest, data)
    partial.unlink(missing_ok=True)
    print(f"{len(data['segments'])} segments, {flagged} with non-Macedonian letters (see \"foreign_letters\")")


if __name__ == "__main__":
    main()
