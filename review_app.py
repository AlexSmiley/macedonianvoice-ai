"""Local review tool for transcribed clips. Run it on your own computer, next to the audio:

    REVIEW_DIR=private_audio uvicorn review_app:app --port 8001

then open http://127.0.0.1:8001/. Nothing leaves your machine. Decisions are written back to the
*.transcribed.json manifests: "approved" sets "reviewed": true, which is what export_dataset.py uses.
"""
import json
import os
from pathlib import Path
try:
    from typing import Literal
except ImportError:  # Python 3.7
    from typing_extensions import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from linguistics import annotate, foreign_letters, suspect_words

STATUSES = ("pending", "approved", "rejected", "non_macedonian")
PAGE = Path(__file__).parent / "static" / "review.html"

app = FastAPI(title="MacedonianVoice review")


def review_dir():
    return Path(os.environ.get("REVIEW_DIR", "private_audio")).resolve()


def manifests():
    """manifest id (its folder name) -> path of *.transcribed.json"""
    found = {}
    for path in sorted(review_dir().glob("*/*.transcribed.json")):
        found[path.parent.name] = path
    return found


def load(manifest_id):
    path = manifests().get(manifest_id)
    if path is None:
        raise HTTPException(404, "Unknown manifest")
    return path, json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def status_of(segment):
    return segment.get("review_status") or ("approved" if segment.get("reviewed") else "pending")


def flagged(segment):
    return bool(segment.get("foreign_letters") or segment.get("suspect_words"))


class Decision(BaseModel):
    text: str = Field(max_length=2000)
    status: Literal["pending", "approved", "rejected", "non_macedonian"]
    speaker: str = Field("", max_length=60)
    note: str = Field("", max_length=500)


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/manifests")
def list_manifests():
    out = []
    for manifest_id, path in manifests().items():
        segments = json.loads(path.read_text(encoding="utf-8"))["segments"]
        counts = {s: 0 for s in STATUSES}
        for segment in segments:
            counts[status_of(segment)] += 1
        approved_seconds = sum(s["end"] - s["start"] for s in segments if status_of(s) == "approved")
        out.append({"id": manifest_id, "segments": len(segments), "flagged": sum(map(flagged, segments)),
                    "approved_minutes": round(approved_seconds / 60, 1), **counts})
    return out


@app.get("/api/manifests/{manifest_id}")
def get_manifest(manifest_id: str):
    _, data = load(manifest_id)
    return [{"index": i, "audio": s["audio"], "start": s["start"], "end": s["end"], "text": s.get("text") or "",
             "status": status_of(s), "speaker": s.get("speaker", ""), "speaker_auto": s.get("speaker_auto", ""),
             "note": s.get("review_note", ""), "foreign_letters": s.get("foreign_letters", []),
             "suspect_words": s.get("suspect_words", []), "stressed": annotate(s.get("text") or "")}
            for i, s in enumerate(data["segments"])]


@app.get("/audio/{manifest_id}/{clip}")
def audio(manifest_id: str, clip: str):
    path, data = load(manifest_id)
    # Serve only clips listed in the manifest: no path from the URL reaches the filesystem.
    if clip not in {s["audio"] for s in data["segments"]}:
        raise HTTPException(404, "Unknown clip")
    return FileResponse(path.parent / clip, media_type="audio/flac" if clip.endswith(".flac") else "audio/wav")


@app.post("/api/manifests/{manifest_id}/{index}")
def decide(manifest_id: str, index: int, decision: Decision):
    path, data = load(manifest_id)
    if not 0 <= index < len(data["segments"]):
        raise HTTPException(404, "Unknown segment")
    segment = data["segments"][index]
    text = decision.text.strip()
    foreign = foreign_letters(text)
    if decision.status == "approved" and foreign:
        letters = ", ".join(f"{c} ({why})" for c, why in foreign)
        raise HTTPException(422, f"Cannot approve: non-Macedonian letters {letters}")
    if decision.status == "approved" and not text:
        raise HTTPException(422, "Cannot approve an empty transcript")
    segment.update({
        "text": text,
        "review_status": decision.status,
        "reviewed": decision.status == "approved",
        "speaker": decision.speaker.strip(),
        "review_note": decision.note.strip(),
        "foreign_letters": [c for c, _ in foreign],
        "suspect_words": [{"word": w, "standard": std, "reason": why} for w, std, why in suspect_words(text)],
    })
    save(path, data)
    return {"status": status_of(segment), "foreign_letters": segment["foreign_letters"],
            "suspect_words": segment["suspect_words"], "stressed": annotate(text)}
