"""First-pass Macedonian transcription. Every segment still needs human review."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from linguistics import foreign_letters, suspect_words  # noqa: E402

# Steers Whisper towards Macedonian spelling (ѓ ќ ѕ љ њ џ ј) and away from Serbian/Bulgarian forms.
MACEDONIAN_PROMPT = "Македонски јазик. Ѓорѓи, ќе дојде, ѕвезда, љубов, коњ, џеб, јас."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", default="large-v3")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    import librosa
    from faster_whisper import WhisperModel

    model = WhisperModel(a.model, device=a.device, compute_type="int8" if a.device == "cpu" else "float16")
    data = json.loads(a.manifest.read_text(encoding="utf-8"))
    dest = a.manifest.with_suffix(".transcribed.json")
    # Checkpoint so a restarted machine resumes instead of starting over.
    partial = a.manifest.with_suffix(".partial.json")
    if partial.exists():
        data = json.loads(partial.read_text(encoding="utf-8"))
    flagged = 0
    for item in data["segments"]:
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
        done = data["segments"].index(item) + 1
        if done % 10 == 0:
            partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{a.manifest.stem}: {done}/{len(data['segments'])} segments", flush=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(f"{len(data['segments'])} segments, {flagged} with non-Macedonian letters (see \"foreign_letters\")")


if __name__ == "__main__":
    main()
