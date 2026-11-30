"""Embed every EDOS post once and cache the vectors (about 10 minutes on a 4-core CPU)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softlabel.data import download, load
from softlabel.encoder import DEFAULT_MODEL, LlamaCppEncoder

download("data")
splits = load("data")
enc = LlamaCppEncoder(DEFAULT_MODEL)
Path(".cache").mkdir(exist_ok=True)
for name, s in splits.items():
    out = Path(f".cache/emb_{name}.npy")
    if out.exists():
        continue
    t = time.time()
    vecs = np.concatenate([enc.encode(s.texts[i : i + 256]) for i in range(0, len(s.texts), 256)])
    np.save(out, vecs)
    print(f"{name}: {vecs.shape} in {time.time() - t:.0f}s ({1000 * (time.time() - t) / len(s.texts):.1f} ms/post)")
