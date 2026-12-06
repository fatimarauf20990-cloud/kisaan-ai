"""Tests for tools/audit_official_split.py summarising (no network)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import audit_official_split as aos  # noqa: E402


def test_summarise_and_from_csv(tmp_path):
    csv = tmp_path / "in.csv"
    pd.DataFrame({"file": ["train/apple scab/a.jpg", "train/apple scab/b.jpg", "train/corn rust/c.jpg",
                           "train/corn rust/d.jpg"], "min_d256": [0, 0, 44, 90]}).to_csv(csv, index=False)
    out = tmp_path / "eda"
    s = aos.main(["--from-csv", str(csv), "--out-dir", str(out), "--seed", "0"])
    assert (s["n_sampled"], s["n_exact"], s["n_within_confirm_threshold"]) == (4, 2, 3)
    assert s["pct_exact"] == 50.0 and s["pct_within_confirm_threshold"] == 75.0
    assert s["confirm_threshold"] == 44
    j = json.loads((out / "official_split_audit.json").read_text())
    assert j["train_zip_url"] == aos.TRAIN_ZIP_URL
    df = pd.read_csv(out / "official_split_audit.csv")
    assert list(df.columns) == ["file", "raw_class", "min_d256"]
    assert list(df.raw_class) == ["apple scab", "apple scab", "corn rust", "corn rust"]
