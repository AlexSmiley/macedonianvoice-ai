import argparse
import json
from pathlib import Path
from faster_whisper import WhisperModel

def main():
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path)
    p.add_argument("--model",default="large-v3")
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    model=WhisperModel(a.model,device=a.device,compute_type="int8" if a.device=="cpu" else "float16")
    data=json.loads(a.manifest.read_text(encoding="utf-8"))
    for item in data["segments"]:
        segments,_=model.transcribe(str(a.manifest.parent/item["audio"]),language="mk",word_timestamps=True)
        segments=list(segments)
        item["text"]=" ".join(s.text.strip() for s in segments)
        item["words"]=[{"word":w.word,"start":w.start,"end":w.end} for s in segments for w in (s.words or [])]
        item["reviewed"]=False
    dest=a.manifest.with_suffix(".transcribed.json")
    dest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
