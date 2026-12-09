# Training preparation
Owner confirmed training permission for five registered sources; redistribution not authorized here. Obtain original audio files through the rights holder or an authorized export. Keep files outside public Git.
Install requirements-audio.txt in a virtual environment.
Run python tools/prepare_audio.py private_audio/reference01.wav private_audio/prepared
Run python tools/transcribe.py private_audio/prepared/reference01.json
Review every segment manually; automatic word timestamps are not validated forced alignment. Silence segmentation may cut words; inspect boundaries.
Candidate neural architecture: VITS with Macedonian phoneme and stress conditioning, subject to checkpoint license and language compatibility review. No neural training implementation or checkpoint yet. Use speaker-disjoint evaluation for a multispeaker model.
