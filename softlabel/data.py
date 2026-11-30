"""Load EDOS and turn the individual annotator votes into soft labels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW = "https://raw.githubusercontent.com/rewire-online/edos/main/data/"
FILES = ("edos_labelled_aggregated.csv", "edos_labelled_individual_annotations.csv")


def download(data_dir: str | Path = "data") -> None:
    import urllib.request

    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (d / f).exists():
            print(f"downloading {f}")
            urllib.request.urlretrieve(RAW + f, d / f)


@dataclass
class Split:
    ids: list[str]
    texts: list[str]
    hard: list[int]        # official aggregated label: 1 = sexist
    soft: list[float]      # fraction of annotators who said "sexist"
    n_annotators: list[int]


def load(data_dir: str | Path = "data") -> dict[str, Split]:
    d = Path(data_dir)
    agg = pd.read_csv(d / FILES[0])
    ind = pd.read_csv(d / FILES[1])
    votes = (
        ind.assign(v=(ind.label_sexist == "sexist").astype(float))
        .groupby("rewire_id")
        .v.agg(["mean", "count"])
    )
    df = agg.join(votes, on="rewire_id")
    if df["mean"].isna().any():
        raise ValueError("some posts have no individual annotations")
    out = {}
    for name in ("train", "dev", "test"):
        s = df[df.split == name]
        out[name] = Split(
            ids=s.rewire_id.tolist(),
            texts=s.text.tolist(),
            hard=(s.label_sexist == "sexist").astype(int).tolist(),
            soft=s["mean"].tolist(),
            n_annotators=s["count"].astype(int).tolist(),
        )
    return out
