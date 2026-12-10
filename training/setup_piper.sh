#!/usr/bin/env bash
# Install Piper training (piper-tts 1.9.0) and build the alignment extension it does not ship.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pip install -q "piper-tts[train]==1.9.0" cython
target="$(python3 -c 'import os, piper_tts; print(os.path.join(os.path.dirname(piper_tts.__file__), "train/vits/monotonic_align"))')"
build="$(mktemp -d)"
cp "$here/monotonic_align/core.pyx" "$build/"
(cd "$build" && cythonize -q -i core.pyx)
mkdir -p "$target/monotonic_align"
cp "$build"/core*.so "$target/monotonic_align/"
python3 -c "from piper_tts.train.vits.monotonic_align import maximum_path; print('piper training ready')"
