# MacedonianVoice AI — V0.1 foundation
Goal: standard literary Macedonian diction, stress and prosody. Experimental, not a trained model.
Run `python -m unittest discover -s tests` and `pip install -r requirements.txt && uvicorn app:app`.
POST /analyze with {"text":"Македонски јазик"} returns provisional lexical stress. POST /synthesize returns baseline WAV using installed eSpeak NG with mk voice; this is not neural speech or a quality benchmark.
Reference URLs are recorded in data/references.json. No audio is downloaded or licensed by this project. Obtain recording rights and speaker consent before ingestion. Do not publish private recordings.
Next: linguist-reviewed lexicon, accentual units, authorized corpus, alignment, neural training, native listener evaluation, frontend and MCP.
