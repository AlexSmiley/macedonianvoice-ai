# MacedonianVoice AI — V0.3 text front-end
Goal: standard literary Macedonian diction, stress and prosody. Experimental, not a trained model.

## Run
```
pip install -r requirements.txt -r requirements-dev.txt
python -m unittest discover -s tests
sudo apt-get install espeak-ng   # baseline voice, optional
uvicorn app:app                  # then open http://127.0.0.1:8000/
```
The page lets you type text, see the stress marks and accentual units, and play the same text read
with this project's rules or with eSpeak NG's own rules, for A/B listening.

## What the front-end does (`linguistics.py`)
- **Normalization:** numbers to words with agreement (`21 книга` → дваесет и една книга,
  `2 дена` → два дена), ordinal years (`во 2026 година` → ... дваесет и шеста година), decimals and percent.
- **Stress:** antepenultimate rule counted over the accentual unit, with syllabic р as a nucleus
  (пр́стен). Priority: explicit mark in the input (U+0301, or ѐ/ѝ inside a word) > `data/lexicon.tsv` > rule.
- **Accentual units:** clitics join the next word (нѐ го знам, не ми гò даде, ѝ рече) and a preposition
  joins a short personal pronoun (зà мене). Lone prepositions and conjunctions stay unstressed (за кнѝга).
- **Voicing:** final devoicing (хлеб [xlɛp]), regressive assimilation (градски [ɡratski], сватба [svadba],
  вторник [ftɔrnik]), prepositions taking the next word's voicing (без бол, од куќа [ɔt]).
- **Synthesis input:** eSpeak NG phonemes with full, unreduced vowels and one stress per accentual unit.
  eSpeak NG's own Macedonian rules reduce unstressed vowels, skip final devoicing and stress clitics separately.

Every word carries a `status`: `explicit_mark`, `seed_lexicon`, `reviewed`, `function_word`,
`heuristic_unverified` or `unsupported`. None of the rules has been validated by a linguist yet;
`tests/test_linguistics.py` lists the cases they currently cover.

## API
- `POST /analyze {"text": ...}`: per word, the stressed form, phonemes, phonetic form after voicing rules,
  syllable count, `stress_vowel_index` (counts vowels and syllabic р from 0; null when another word of
  the unit carries the stress), accentual unit and status.
- `POST /annotate`: normalized text, stress-marked text and the eSpeak NG phoneme string.
- `POST /synthesize {"text", "mode": "frontend"|"espeak", "rate", "pitch"}`: WAV from eSpeak NG.
  Baseline only, not neural speech or a quality benchmark.

## Data and rights
Reference URLs are recorded in `data/references.json`. No audio is downloaded or licensed by this project.
Obtain recording rights and speaker consent before ingestion. Do not publish private recordings.
Training preparation: `docs/training.md`. Evaluation protocol: `docs/evaluation.md`.

Next: linguist review of the rules and lexicon, authorized corpus, forced alignment, neural training
(VITS with these phonemes and stress marks), native listener evaluation.
