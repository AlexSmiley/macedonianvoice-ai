"""Prepare locally supplied, authorized recordings; never publish raw audio.

Clips end at pauses, never in the middle of speech, unless a single breath group
is longer than --max-seconds; then it is cut at its quietest point.
"""
import argparse
import json
from pathlib import Path

SR = 24000
HOP = 256


def plan_clips(intervals, sr, min_len, max_len, max_gap, rms=None):
    """Merge non-silent intervals (sample ranges) into clips of min_len..max_len seconds.

    Neighbouring intervals join when the pause between them is at most max_gap seconds
    and the result stays within max_len. An interval longer than max_len is split at the
    quietest frame (from ``rms``, frames of HOP samples) inside the allowed window.
    """
    pieces = []  # (start, end, may merge with the previous piece)
    for start, end in intervals:
        start, end = int(start), int(end)
        mergeable = True
        while (end - start) / sr > max_len:
            lo, hi = start + int(min_len * sr), start + int(max_len * sr)
            if rms is not None and hi // HOP > lo // HOP:
                window = range(lo // HOP, hi // HOP)
                cut = min(window, key=lambda frame: rms[frame]) * HOP
            else:
                cut = hi
            if cut <= start:  # a window shorter than one frame must still move forward
                cut = hi
            pieces.append((start, cut, mergeable))
            start, mergeable = cut, False  # never glue a forced cut back together
        pieces.append((start, end, mergeable))

    clips = []
    for start, end, mergeable in pieces:
        if clips and mergeable:
            prev_start, prev_end = clips[-1]
            if (start - prev_end) / sr <= max_gap and (end - prev_start) / sr <= max_len:
                clips[-1] = (prev_start, end)
                continue
        clips.append((start, end))
    return [(a, b) for a, b in clips if (b - a) / sr >= min_len]


def prepare(source, output, min_len=1.5, max_len=12.0, max_gap=0.35, top_db=35, pad=0.1):
    import librosa
    import numpy as np
    import soundfile as sf

    output.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(source, sr=SR, mono=True)
    if not len(y):
        raise ValueError("Empty audio")
    peak = float(np.max(np.abs(y)))
    # Pitch statistics on at most five minutes: pyin is slow on long recordings.
    sample = y[: 300 * sr]
    f0, voiced, _ = librosa.pyin(sample, fmin=65, fmax=500, sr=sr)
    pitch = f0[np.isfinite(f0)]
    stats = {"source": source.name, "duration_seconds": len(y) / sr,
             "median_f0_hz": float(np.median(pitch)) if len(pitch) else None,
             "voiced_frame_fraction": float(np.mean(voiced)),
             "rms": float(np.sqrt(np.mean(y * y))),
             "peak": peak, "possible_clipping": peak >= 0.999}

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=HOP)
    segments = []
    for start, end in plan_clips(intervals, sr, min_len, max_len, max_gap, rms):
        a, b = max(0, start - int(pad * sr)), min(len(y), end + int(pad * sr))
        clip = y[a:b]
        name = f"{source.stem}_{len(segments):05d}.wav"
        sf.write(output / name, clip, sr, subtype="PCM_16")
        segments.append({"audio": name, "source": source.name, "start": a / sr, "end": b / sr,
                         "peak": float(np.max(np.abs(clip))), "text": None, "reviewed": False})
    manifest = {"statistics": stats, "segments": segments}
    (output / (source.stem + ".json")).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--min-seconds", type=float, default=1.5)
    p.add_argument("--max-seconds", type=float, default=12.0)
    p.add_argument("--max-gap", type=float, default=0.35, help="longest pause kept inside one clip, seconds")
    p.add_argument("--top-db", type=float, default=35)
    a = p.parse_args()
    result = prepare(a.source, a.output, a.min_seconds, a.max_seconds, a.max_gap, a.top_db)
    print(f"{len(result['segments'])} clips written to {a.output}")
