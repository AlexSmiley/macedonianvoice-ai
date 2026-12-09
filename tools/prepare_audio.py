"""Prepare locally supplied, authorized recordings; never publish raw audio."""
import argparse
import json
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

def prepare(source, output):
    output.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(source, sr=24000, mono=True)
    if not len(y):
        raise ValueError("Empty audio")
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr)
    pitch = f0[np.isfinite(f0)]
    stats = {"source":source.name,"duration_seconds":len(y)/sr,
             "median_f0_hz":float(np.median(pitch)) if len(pitch) else None,
             "voiced_frame_fraction":float(np.mean(voiced)),
             "rms":float(np.sqrt(np.mean(y*y)))}
    segments = []
    for start,end in librosa.effects.split(y, top_db=35):
        for a in range(int(start),int(end),12*sr):
            b=min(a+12*sr,int(end))
            if b-a < sr:
                continue
            name=f"{source.stem}_{len(segments):05d}.wav"
            sf.write(output/name,y[a:b],sr,subtype="PCM_16")
            segments.append({"audio":name,"start":a/sr,"end":b/sr,"text":None,"reviewed":False})
    (output/(source.stem+".json")).write_text(json.dumps({"statistics":stats,"segments":segments},ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    prepare(a.source,a.output)
