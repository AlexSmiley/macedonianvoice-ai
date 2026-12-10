"""Group transcribed clips by voice, so one voice can be chosen for training.

    python tools/speakers.py private_audio/*/*.transcribed.json [--threshold 0.35]

Each clip gets a voice print (SpeechBrain ECAPA-TDNN trained on VoxCeleb, Apache-2.0). Clips whose
prints are close are grouped across all files, and each segment gets ``speaker_auto`` ("глас_01", ...),
which the review tool shows and ``export_dataset.py --speaker`` can filter on. A reviewer's own
``speaker`` label always wins over the automatic one. Prints are cached next to each manifest
(``<manifest>.voiceprints.npz``), so a rerun only computes new clips.

The automatic groups are a starting point: listen before trusting them. AI-generated voices,
music beds and telephone-quality audio can split one voice into several groups, or merge two.

Safety: the model's own configuration file is never executed. The network is built here with
the published hyperparameters and only its weights are loaded, with torch.load(weights_only=True).
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_REPO = "speechbrain/spkrec-ecapa-voxceleb"
MIN_SECONDS = 1.0  # shorter clips give unreliable prints and are left unassigned


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_encoder():
    import torch
    from huggingface_hub import hf_hub_download
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

    model = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                       dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
    weights = torch.load(hf_hub_download(MODEL_REPO, "embedding_model.ckpt"), map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    fbank = Fbank(n_mels=80)

    def embed(wave):
        with torch.no_grad():
            feats = fbank(torch.from_numpy(wave).float().unsqueeze(0))
            feats = feats - feats.mean(dim=1, keepdim=True)  # sentence mean normalisation, as in the recipe
            vector = model(feats).squeeze().numpy()
        return vector / np.linalg.norm(vector)

    return embed


def voiceprints(manifest_path, embed_fn):
    """{clip name: unit vector} for every clip of at least MIN_SECONDS, using the cache."""
    import librosa

    cache_path = manifest_path.with_name(manifest_path.name + ".voiceprints.npz")
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    prints, changed = {}, False
    for seg in data["segments"]:
        name = seg["audio"]
        if seg["end"] - seg["start"] < MIN_SECONDS:
            continue
        if name not in cache:
            wave, _ = librosa.load(manifest_path.parent / name, sr=16000, mono=True)
            cache[name] = embed_fn()(wave)
            changed = True
        prints[name] = cache[name]
    if changed:
        tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
        np.savez(tmp, **cache)
        os.replace(tmp, cache_path)
    return prints


def cluster(vectors, threshold):
    """Agglomerative clustering on cosine distance; labels numbered by total size, largest first."""
    from sklearn.cluster import AgglomerativeClustering

    if len(vectors) == 1:
        return [0]
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=threshold).fit_predict(np.stack(vectors))
    return labels


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifests", nargs="+", type=Path)
    p.add_argument("--threshold", type=float, default=0.35,
                   help="cosine distance under which clips count as one voice (lower = stricter)")
    p.add_argument("--dry-run", action="store_true", help="report only, do not write speaker_auto")
    a = p.parse_args(argv)

    encoder = {}

    def embed_fn():
        if "fn" not in encoder:
            encoder["fn"] = load_encoder()
        return encoder["fn"]

    keys, vectors, seconds = [], [], []
    for manifest in a.manifests:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        length = {s["audio"]: s["end"] - s["start"] for s in data["segments"]}
        for name, vector in voiceprints(manifest, embed_fn).items():
            keys.append((manifest, name))
            vectors.append(vector)
            seconds.append(length[name])
    if not vectors:
        sys.exit("no clips long enough to compare")

    labels = cluster(vectors, a.threshold)
    totals = defaultdict(float)
    for label, sec in zip(labels, seconds):
        totals[label] += sec
    order = sorted(totals, key=lambda k: -totals[k])
    names = {label: f"глас_{i + 1:02d}" for i, label in enumerate(order)}

    by_manifest = defaultdict(dict)
    per_voice = defaultdict(lambda: defaultdict(float))
    for (manifest, clip), label, sec in zip(keys, labels, seconds):
        by_manifest[manifest][clip] = names[label]
        per_voice[names[label]][manifest.parent.name.removeprefix("prepared_")] += sec

    print(f"{len(vectors)} clips, {len(order)} voices (threshold {a.threshold})")
    for label in order:
        voice = names[label]
        sources = sorted(per_voice[voice].items(), key=lambda kv: -kv[1])
        where = ", ".join(f"{src} {sec / 60:.1f}" for src, sec in sources[:4]) + (" …" if len(sources) > 4 else "")
        print(f"  {voice}: {totals[label] / 60:6.1f} min  ({where})")

    if a.dry_run:
        return
    for manifest, assigned in by_manifest.items():
        # Re-read just before writing so a review made meanwhile is kept.
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for seg in data["segments"]:
            if seg["audio"] in assigned:
                seg["speaker_auto"] = assigned[seg["audio"]]
            else:
                seg.pop("speaker_auto", None)
        write_json(manifest, data)


if __name__ == "__main__":
    main()
