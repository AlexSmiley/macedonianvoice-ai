import subprocess
import shutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from linguistics import analyze

app = FastAPI(title="MacedonianVoice AI", version="0.1.0")
class Request(BaseModel):
    text: str = Field(min_length=1,max_length=2000)

@app.post("/analyze")
def analysis(request: Request):
    return analyze(request.text)

@app.post("/synthesize")
def synthesize(request: Request):
    exe = shutil.which("espeak-ng")
    if not exe:
        raise HTTPException(503,"Baseline engine not installed")
    try:
        audio = subprocess.run([exe,"-v","mk","--stdout","--stdin"],input=request.text.encode(),capture_output=True,check=True,timeout=15).stdout
    except (subprocess.SubprocessError,OSError):
        raise HTTPException(503,"Baseline synthesis unavailable")
    return Response(audio,media_type="audio/wav")
