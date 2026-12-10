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
