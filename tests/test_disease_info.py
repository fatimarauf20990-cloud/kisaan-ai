import json
import re

from kisaan.labels import class_ids

PATH = "src/kisaan/disease_info.json"
TYPES = {"fungal", "bacterial", "viral", "pest", "physiological", "healthy", "unspecified"}
FORBIDDEN = re.compile(r"\b(pesticide|fungicide|insecticide|spray|spraying|dose|dosage|mg|ml/l|ml|treat|treatment)\b",
                       re.I)


def _load():
    from kisaan.app_helpers import DISEASE_INFO_PATH
    return json.loads(DISEASE_INFO_PATH.read_text(encoding="utf-8"))


def test_every_class_has_valid_entry():
    info = _load()
    assert "_meta" in info and info["_meta"]["status"].startswith("draft")
    for cid in class_ids():
        e = info[cid]
        assert set(e) == {"summary", "type"}
        assert e["summary"].strip()
        assert e["type"] in TYPES
    assert set(info) - {"_meta"} == set(class_ids())


def test_healthy_classes_typed_healthy():
    info = _load()
    for cid in class_ids():
        assert (info[cid]["type"] == "healthy") == cid.endswith("__healthy")


def test_no_treatment_advice_words():
    for cid, e in _load().items():
        if cid != "_meta":
            assert not FORBIDDEN.search(e["summary"]), cid
