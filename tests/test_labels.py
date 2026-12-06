import json
import re
from pathlib import Path

from kisaan.labels import CLASSES, ID_TO_INFO, RAW_TO_ID, class_ids

LIST = Path(__file__).resolve().parents[1] / "data" / "meta" / "originals_file_list.json"


def test_counts_and_unique():
    assert len(CLASSES) == 52
    assert len(set(class_ids())) == 52
    assert sum(c.is_healthy for c in CLASSES) == 11
    assert sum(not c.is_healthy for c in CLASSES) == 41


def test_slugs_and_order():
    ids = class_ids()
    assert ids == sorted(ids)
    for c in CLASSES:
        assert re.fullmatch(r"[a-z]+__[a-z_]+", c.id)
        assert c.id == f"{c.crop.lower()}__{c.condition}"
        assert (c.condition == "healthy") == c.is_healthy
        assert ID_TO_INFO[c.id] is c
    assert ID_TO_INFO["maize__gray_leaf_spot"].display_name == "Maize (corn) \u2014 Gray leaf spot"
    assert ID_TO_INFO["tomato__healthy"].display_name == "Tomato \u2014 Healthy"


def test_every_raw_folder_maps():
    entries = json.loads(LIST.read_text(encoding="utf-8"))
    folders = {n.split("/")[1] for n, _ in entries if n.count("/") >= 2 and n.split("/")[1]}
    assert len(folders) == 52
    assert folders == set(RAW_TO_ID)
