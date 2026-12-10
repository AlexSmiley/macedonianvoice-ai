import io
import os
import shutil
import subprocess
import wave
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from linguistics import analyze, annotate, normalize, to_espeak, to_piper_phonemes

app = FastAPI(title="MacedonianVoice AI", version="0.3.0")
PAGE = Path(__file__).parent / "static" / "index.html"


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SynthesisRequest(Request):
    # "frontend": this project's stress, accentual units and voicing rules drive eSpeak NG.
    # "espeak": eSpeak NG's own Macedonian rules, for A/B comparison.
    # "neural": a trained Piper voice (VOICE_MODEL=path/to/voice.onnx), fed this project's phonemes.
    mode: Literal["frontend", "espeak", "neural"] = "frontend"
    rate: int = Field(150, ge=80, le=300, description="words per minute")
    pitch: int = Field(45, ge=0, le=99)


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.read_text(encoding="utf-8")


@app.post("/analyze")
def analysis(request: Request):
    return analyze(request.text)


@app.post("/annotate")
def annotation(request: Request):
    return {"normalized": normalize(request.text), "stressed": annotate(request.text), "espeak": to_espeak(request.text)}


@lru_cache(maxsize=1)
def neural_voice(path):
    from piper_tts import PiperVoice  # optional dependency: only needed for mode "neural"

    return PiperVoice.load(path)


def synthesize_neural(request):
    path = os.environ.get("VOICE_MODEL")
    if not path or not Path(path).is_file():
        raise HTTPException(503, "No neural voice configured: set VOICE_MODEL to a trained .onnx voice")
    phonemes = to_piper_phonemes(request.text)
    if not phonemes:
        raise HTTPException(422, "Nothing to read")
    voice = neural_voice(path)
    if voice.config.phoneme_type != "text":
        raise HTTPException(503, "VOICE_MODEL must be a voice trained with phoneme_type \"text\"")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        # Piper's length_scale is the inverse of speed; 150 words per minute is the neutral rate here.
        from piper_tts import SynthesisConfig

        voice.synthesize_wav(phonemes, wav, syn_config=SynthesisConfig(length_scale=150 / request.rate))
    return Response(buffer.getvalue(), media_type="audio/wav")


@app.post("/synthesize")
def synthesize(request: SynthesisRequest):
    if request.mode == "neural":
        return synthesize_neural(request)
    exe = shutil.which("espeak-ng")
    if not exe:
        raise HTTPException(503, "Baseline engine not installed")
    text = to_espeak(request.text) if request.mode == "frontend" else request.text
    if not text:
        raise HTTPException(422, "Nothing to read")
    command = [exe, "-v", "mk", "-s", str(request.rate), "-p", str(request.pitch), "--stdout", "--stdin"]
    try:
        audio = subprocess.run(command, input=text.encode(), capture_output=True, check=True, timeout=15).stdout
    except (subprocess.SubprocessError, OSError):
        raise HTTPException(503, "Baseline synthesis unavailable")
    return Response(audio, media_type="audio/wav")
