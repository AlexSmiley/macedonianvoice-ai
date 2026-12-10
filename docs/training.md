# Training preparation
Owner confirmed training permission for five registered sources; redistribution not authorized here. Obtain original audio files through the rights holder or an authorized export. Keep files outside public Git.

1. Install requirements-audio.txt in a virtual environment.
2. Segment: `python tools/prepare_audio.py private_audio/reference01.wav private_audio/prepared`
   Clips are cut at pauses (default 1.5–12 s, pauses up to 0.35 s kept inside a clip). A breath group longer than 12 s is cut at its quietest point; listen to those boundaries. The manifest records each clip's peak; `possible_clipping` in the statistics flags distorted sources.
3. Transcribe: `python tools/transcribe.py private_audio/prepared/reference01.json`
   The manifest marks each segment with `foreign_letters` (Serbian ћ ђ, Bulgarian/Russian ъ щ я й, Latin) and `suspect_words` (Macedonian letters but a Serbian, Bulgarian or non-standard form: ке, је, почетак-, театр). Listen to these first: they show whether the voice itself mixes in another language. Transcription saves a checkpoint every 10 segments and resumes after a restart.
4. Review every segment manually: correct the text, write numbers as the speaker said them, and set `"reviewed": true`. To record the stress the speaker actually used where it differs from the rule, put U+0301 on the stressed vowel; the front-end honours it. Automatic word timestamps are not validated forced alignment.
5. Export: `python tools/export_dataset.py private_audio/prepared/*.transcribed.json --out private_audio/dataset --val-sources reference05.wav`
   Only reviewed segments are written. Lines are `audio|text|stressed text|IPA`. Validation is split by source recording, never by clip.

Candidate neural architecture: VITS trained on the IPA column (stress marked with ˈ before the stressed nucleus), subject to checkpoint license and language compatibility review. No neural training implementation or checkpoint yet. Use speaker-disjoint evaluation for a multispeaker model.

## Review the transcripts

```
REVIEW_DIR=private_audio uvicorn review_app:app --port 8001
```

Open http://localhost:8001, listen to each clip, correct the text, and press **Одобри** (Ctrl+Enter).
Use **Не е македонски** for anything Serbian, Bulgarian or mixed: those clips never reach training.
Approval is refused while a non-Macedonian letter remains. Write the voice's name in the speaker field:
a voice is trained from **one** speaker only.

## Neural voice (Piper)

There is no ready-made Macedonian neural voice (Meta MMS has no Macedonian model). We fine-tune Piper's
**English-only** base model, so no Serbian or Bulgarian voice data is involved. Pronunciation comes from
`linguistics.py`: the model is given our phonemes (stress, accentual units, voicing), not letters.

Macedonian has 31 phonemes, one per letter, and each has exactly one symbol (`PIPER` in `linguistics.py`).
ѕ /ʣ/ (as in English "beds"), ц /ʦ/ ("bats"), ч /ʧ/ ("chill") and џ /ʤ/ ("judge") are each one letter and
get one symbol, so ц is never confused with т+с ("оцека" ≠ "отсека"). Letter values follow
macedonianlanguage.org, "The Macedonian Alphabet and Pronunciation".

1. Export the approved clips of one voice:
   `python tools/export_dataset.py private_audio/*/*.transcribed.json --format piper --speaker "<name>" --out dataset`
2. Train on a GPU: open `training/train_macedonian_voice.ipynb` in Google Colab (or run
   `bash training/setup_piper.sh && training/train_mk.sh dataset out` on a GPU machine).
3. Use it: `VOICE_MODEL=out/mk_voice.onnx uvicorn app:app`, then press **▶ Neural voice**.

About 1–3 hours of clean approved speech from one voice is a good first target.
