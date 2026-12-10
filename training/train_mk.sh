#!/usr/bin/env bash
# Fine-tune a Macedonian Piper voice on a folder made by:
#   python tools/export_dataset.py ... --format piper --speaker <one voice> --out DATASET
# Usage: training/train_mk.sh DATASET OUTPUT [extra piper_tts.train arguments, e.g. --trainer.max_epochs 500]
# Needs a GPU for real training (accelerator auto-detects; CPU works only for a smoke test).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dataset="$(realpath "$1")"; out="$(realpath -m "$2")"; shift 2
mkdir -p "$out"
base="$out/base_model.ckpt"
if [ ! -s "$base" ]; then
  echo "Downloading Piper's English-only base model (LibriTTS-R, CC BY 4.0, ~900 MB)"
  curl -fL -o "$base" "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/_base_model/base_model.ckpt"
fi
cd "$out"
python3 -m piper_tts.train fit -c "$here/finetune_mk.yaml" \
  --data.csv_path "$dataset/metadata.csv" --data.audio_dir "$dataset/wavs" \
  --data.cache_dir "$out/cache" --data.config_path "$out/mk_voice.onnx.json" --data.voice_name mk_voice \
  --model.warmstart_ckpt "$base" "$@"
last="$(ls -t "$out"/lightning_logs/version_*/checkpoints/last.ckpt | head -1)"
python3 -m piper_tts.train.export_onnx --checkpoint "$last" --output-file "$out/mk_voice.onnx"
echo "Voice ready: $out/mk_voice.onnx (+ mk_voice.onnx.json). Try it: VOICE_MODEL=$out/mk_voice.onnx uvicorn app:app"
