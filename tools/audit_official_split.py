"""Audit the official PlantCity train.zip for leakage against the original (test.zip) images.

A random sample of image entries is read from the official training archive over HTTP range requests
(the archive is never downloaded in full). For each sampled image the 256-bit pHash of all 8
rotations/mirrors is compared with the 256-bit pHash of every ORIGINAL image of the same raw class
(data/splits/phash_cache.csv); the minimum Hamming distance is kept.

Outputs: outputs/eda/official_split_audit.csv and outputs/eda/official_split_audit.json.

  python tools/audit_official_split.py                       # runs the network audit
  python tools/audit_official_split.py --from-csv audit.csv  # only rebuild the outputs from a CSV
"""
from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

TRAIN_ZIP_URL = ("https://data.mendeley.com/public-files/datasets/w8kh2xkspx/files/"
                 "09b2fa7e-ffc1-412f-a717-f0078c4861b5/file_downloaded")
CONFIRM_THRESHOLD = 44
METHOD = ("256-bit pHash (imagehash.phash, hash_size=16) of the 8 rotations/mirrors of each sampled "
          "official-training image; minimum Hamming distance to any original image of the same raw class")


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url = urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})).url
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}",
                                                        "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data


def raw_class_of(entry: str) -> str:
    """'train/<raw class>/<file>' -> '<raw class>'."""
    parts = entry.split("/")
    return parts[1] if len(parts) >= 3 else parts[0]


def summarise(df: pd.DataFrame, seed: int, url: str = TRAIN_ZIP_URL,
              confirm_threshold: int = CONFIRM_THRESHOLD) -> dict:
    """Summary dict from a frame with a min_d256 column."""
    n = int(len(df))
    d = df["min_d256"]
    n_exact = int((d == 0).sum())
    n_conf = int((d <= confirm_threshold).sum())
    return {"n_sampled": n, "seed": seed, "n_exact": n_exact, "n_within_confirm_threshold": n_conf,
            "confirm_threshold": confirm_threshold,
            "pct_exact": 100.0 * n_exact / n if n else 0.0,
            "pct_within_confirm_threshold": 100.0 * n_conf / n if n else 0.0,
            "method": METHOD, "train_zip_url": url}


def write_outputs(df: pd.DataFrame, out_dir, seed: int, url: str = TRAIN_ZIP_URL) -> dict:
    df = df.copy()
    if "raw_class" not in df.columns:
        df.insert(1, "raw_class", df["file"].map(raw_class_of))
    df = df[["file", "raw_class", "min_d256"]]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "official_split_audit.csv", index=False)
    summ = summarise(df, seed, url)
    (out / "official_split_audit.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    return summ


def run_audit(cache_csv, n: int, seed: int, url: str = TRAIN_ZIP_URL) -> pd.DataFrame:
    import imagehash
    from PIL import Image, ImageOps

    zf = zipfile.ZipFile(HttpRangeFile(url))
    names = [i.filename for i in zf.infolist() if not i.filename.endswith("/")]
    random.seed(seed)
    sample = random.sample(names, n)

    cache = pd.read_csv(cache_csv)
    cache["raw_class"] = cache.iloc[:, 0].str.split("/").str[0]
    pcol = next(c for c in cache.columns if c.startswith("phash256"))
    orig = {k: [imagehash.hex_to_hash(h) for h in g[pcol].dropna()] for k, g in cache.groupby("raw_class")}

    def variants(im):
        for r in (0, 90, 180, 270):
            x = im.rotate(r, expand=True)
            yield x
            yield ImageOps.mirror(x)

    rows = []
    for name in sample:
        cls = raw_class_of(name)
        im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
        d = min(min(imagehash.phash(v, hash_size=16) - o for o in orig[cls]) for v in variants(im))
        rows.append({"file": name, "raw_class": cls, "min_d256": int(d)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--url", default=TRAIN_ZIP_URL)
    ap.add_argument("--phash-cache", default="data/splits/phash_cache.csv")
    ap.add_argument("--out-dir", default="outputs/eda")
    ap.add_argument("--from-csv", help="CSV with columns file,min_d256: skip the network audit")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.from_csv) if a.from_csv else run_audit(a.phash_cache, a.n, a.seed, a.url)
    summ = write_outputs(df, a.out_dir, a.seed, a.url)
    print(json.dumps(summ, indent=2))
    return summ


if __name__ == "__main__":
    main()
