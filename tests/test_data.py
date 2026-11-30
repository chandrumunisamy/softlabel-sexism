from pathlib import Path

import pytest

from softlabel.data import load

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not (DATA / "edos_labelled_individual_annotations.csv").exists(), reason="EDOS not downloaded")
def test_edos_soft_labels():
    s = load(DATA)
    assert {k: len(v.ids) for k, v in s.items()} == {"train": 14000, "dev": 2000, "test": 4000}
    for split in s.values():
        assert set(split.n_annotators) == {3}
        assert {round(p, 3) for p in split.soft} <= {0.0, 0.333, 0.667, 1.0}
