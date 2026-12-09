import shutil
import subprocess
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from linguistics import analyze, annotate, normalize, to_espeak

app = FastAPI(title="MacedonianVoice AI", version="0.3.0")
PAGE = Path(__file__).parent / "static" / "index.html"


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SynthesisRequest(Request):
    # "frontend": this project's stress, accentual units and voicing rules drive eSpeak NG.
    # "espeak": eSpeak NG's own Macedonian rules, for A/B comparison.
    mode: Literal["frontend", "espeak"] = "frontend"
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


@app.post("/synthesize")
def synthesize(request: SynthesisRequest):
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
