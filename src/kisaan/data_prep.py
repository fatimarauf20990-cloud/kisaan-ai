"""Dataset preparation: extract, validate, deduplicate-group, split, EDA report.

Usage (from repo root):
    PYTHONPATH=src python -m kisaan.data_prep \
        --zip data/raw/plantcity_originals_test.zip --images-dir data/images \
        --out data/splits/manifest.csv --report-dir outputs/eda

Split method: deterministic greedy per-class assignment of *duplicate groups*.
Within each class, groups are ordered by size (largest first, ties broken by a
seeded shuffle) and each is given to the split whose image-count deficit versus
its 70/15/15 target is largest. Near-duplicates (pHash Hamming distance <=
threshold, union-find) form one group and never cross splits.

Label conflicts (the same photo / leaf filed under different classes) are found in two stages:
candidates are cross-label pairs with 64-bit pHash distance <= conflict_candidate_threshold;
a candidate is confirmed when the 256-bit pHash (hash_size=16) distance is <=
conflict_confirm_threshold (this rejects different leaves on similar backgrounds). Images that
are endpoints of confirmed pairs are excluded from the manifest; all candidate pairs are listed
in label_conflict_pairs.csv, confirmed clusters in label_conflicts.csv / split_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import posixpath
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import imagehash

from .labels import ID_TO_INFO, RAW_TO_ID, class_ids

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
MANIFEST_COLUMNS = ["filepath", "raw_class", "label", "label_index", "split", "group_id", "phash"]


# ----------------------------------------------------------------- extraction
def _safe_parts(name: str) -> list[str]:
    """Split a zip entry name into parts, rejecting zip-slip style paths."""
    norm = name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) > 1 and norm[1] == ":"):
        raise ValueError(f"Unsafe absolute path in zip: {name!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"Unsafe '..' path in zip: {name!r}")
    return parts


def _image_entries(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Map '<class folder>/<file>' -> ZipInfo for image members (validates all names)."""
    out: dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        parts = _safe_parts(info.filename)  # validate every entry, dirs included
        if info.is_dir() or len(parts) < 2:
            continue
        if Path(parts[-1]).suffix.lower() not in IMAGE_EXTS:
            continue
        rel = f"{parts[-2]}/{parts[-1]}"  # drops the leading 'test/'
        out[rel] = info
    return out


def extract_zip(zip_path: Path, images_dir: Path) -> int:
    """Extract images into images_dir/<raw class>/<file>. Skips if already complete."""
    images_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        entries = _image_entries(zf)
        todo = {}
        for rel, info in entries.items():
            dest = images_dir / rel
            if not (dest.is_file() and dest.stat().st_size == info.file_size):
                todo[rel] = info
        for rel, info in todo.items():
            dest = images_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as dst:
                dst.write(src.read())
    return len(entries)


# ------------------------------------------------------------------- hashing
def _load_cache(path: Path) -> dict[tuple[str, int], dict]:
    cache: dict[tuple[str, int], dict] = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cache[(r["filepath"], int(r["size"]))] = r
    return cache


def _save_cache(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filepath", "size", "phash", "phash256", "width", "height", "status", "sha1"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["filepath"]))


def _hash_one(path: Path) -> dict:
    sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
    try:
        with Image.open(path) as im:
            im.load()  # full decode catches truncated files
            w, h = im.size
            rgb = im.convert("RGB")
            ph = str(imagehash.phash(rgb))
            ph256 = str(imagehash.phash(rgb, hash_size=16))
        return {"phash": ph, "phash256": ph256, "width": w, "height": h, "status": "ok", "sha1": sha1}
    except Exception:
        return {"phash": "", "phash256": "", "width": 0, "height": 0, "status": "corrupt", "sha1": sha1}


def hash_images(images_dir: Path, rels: list[str], cache_path: Path) -> list[dict]:
    """Return one record per relative path (sorted), using/refreshing the cache."""
    cache = _load_cache(cache_path)
    records = []
    for rel in sorted(rels):
        size = (images_dir / rel).stat().st_size
        hit = cache.get((rel, size))
        # caches written before sha1 / phash256 existed are refreshed
        if hit is None or not hit.get("sha1") or (hit.get("status") == "ok" and not hit.get("phash256")):
            hit = {"filepath": rel, "size": size, **_hash_one(images_dir / rel)}
        records.append({**hit, "size": int(size), "width": int(hit["width"]), "height": int(hit["height"])})
    _save_cache(cache_path, records)
    return records


# ------------------------------------------------------------------ grouping
def group_near_duplicates(hashes: list[int], threshold: int, chunk: int = 1024) -> list[int]:
    """Cluster items whose 64-bit hashes are within Hamming distance <= threshold (transitively).

    Pairwise distances are computed with numpy in row chunks: hashes become +-1 float32 bit
    vectors B, and distance = (64 - B @ B.T) / 2 (exact for these small integers). Returns the
    smallest member index of each item's cluster, so results are deterministic.
    """
    n = len(hashes)
    if n == 0:
        return []
    arr = np.array(hashes, dtype=np.uint64)
    bits = np.unpackbits(arr.astype(">u8").view(np.uint8).reshape(n, 8), axis=1)
    pm = bits.astype(np.float32) * 2 - 1
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for lo in range(0, n, chunk):
        dist = (64 - pm[lo:lo + chunk] @ pm.T) / 2
        ii, jj = np.nonzero(dist <= threshold)
        for i, j in zip((ii + lo).tolist(), jj.tolist()):
            if j > i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]


def assign_splits(group_sizes: list[int], rng: np.random.RandomState) -> list[str]:
    """Greedy deficit assignment of groups (given by size) to splits."""
    n = sum(group_sizes)
    target = {s: n * RATIOS[s] for s in SPLITS}
    cur = {s: 0 for s in SPLITS}
    tiebreak = rng.permutation(len(group_sizes))
    order = sorted(range(len(group_sizes)), key=lambda g: (-group_sizes[g], tiebreak[g]))
    result = [""] * len(group_sizes)
    for g in order:
        best = max(SPLITS, key=lambda s: (target[s] - cur[s], -SPLITS.index(s)))
        result[g] = best
        cur[best] += group_sizes[g]
    return result


# ---------------------------------------------------------------------- main
def _label_of(r: dict) -> str:
    return RAW_TO_ID[r["filepath"].split("/")[0]]


def candidate_conflict_pairs(hashes: list[int], labels: list[str], threshold: int,
                             chunk: int = 1024) -> list[tuple[int, int, int]]:
    """All (i, j, d64) with i < j, different labels and 64-bit Hamming distance <= threshold."""
    n = len(hashes)
    if n == 0:
        return []
    arr = np.array(hashes, dtype=np.uint64)
    bits = np.unpackbits(arr.astype(">u8").view(np.uint8).reshape(n, 8), axis=1)
    pm = bits.astype(np.float32) * 2 - 1
    lab_codes = {l: k for k, l in enumerate(sorted(set(labels)))}
    lab = np.array([lab_codes[l] for l in labels])
    out = []
    for lo in range(0, n, chunk):
        dist = (64 - pm[lo:lo + chunk] @ pm.T) / 2
        ii, jj = np.nonzero(dist <= threshold)
        for i, j in zip((ii + lo).tolist(), jj.tolist()):
            if j > i and lab[i] != lab[j]:
                out.append((i, j, int(dist[i - lo, j])))
    return sorted(out)


def find_label_conflicts(items: list[dict], candidate_threshold: int = 10,
                         confirm_threshold: int = 44) -> tuple[list[list[dict]], list[dict]]:
    """Two-stage label-conflict detection.

    Returns (clusters, pairs). pairs lists every candidate (d64 <= candidate_threshold, different
    labels) with its 256-bit distance and a `confirmed` flag. clusters are union-find components of
    confirmed pairs only, containing just the endpoint records (filepath order).
    """
    labels = [_label_of(r) for r in items]
    cand = candidate_conflict_pairs([int(r["phash"], 16) for r in items], labels, candidate_threshold)
    pairs = []
    parent: dict[int, int] = {}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, d64 in cand:
        d256 = (int(items[i]["phash256"], 16) ^ int(items[j]["phash256"], 16)).bit_count()
        ok = d256 <= confirm_threshold
        pairs.append({"filepath_a": items[i]["filepath"], "label_a": labels[i],
                      "filepath_b": items[j]["filepath"], "label_b": labels[j],
                      "d64": d64, "d256": d256, "confirmed": ok})
        if ok:
            for k in (i, j):
                parent.setdefault(k, k)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[dict]] = defaultdict(list)
    for k in sorted(parent):
        groups[find(k)].append(items[k])
    clusters = [groups[r] for r in sorted(groups)]
    return clusters, pairs


def build_manifest(records: list[dict], threshold: int, seed: int, return_conflicts: bool = False,
                   candidate_threshold: int = 10, confirm_threshold: int = 44):
    ok = sorted((r for r in records if r["status"] == "ok"), key=lambda r: r["filepath"])
    for r in ok:
        raw = r["filepath"].split("/")[0]
        if raw not in RAW_TO_ID:
            raise ValueError(f"Unknown class folder: {raw!r}")
    # near-duplicate groups (64-bit, conservative) used for split assignment
    roots_all = group_near_duplicates([int(r["phash"], 16) for r in ok], threshold)
    conflicts, pairs = find_label_conflicts(ok, candidate_threshold, confirm_threshold)
    excluded = {r["filepath"] for c in conflicts for r in c}
    by_class: dict[str, list[tuple[dict, int]]] = defaultdict(list)
    for r, root in zip(ok, roots_all):
        if r["filepath"] not in excluded:
            by_class[r["filepath"].split("/")[0]].append((r, root))
    rows = []
    for raw in sorted(by_class):
        label = RAW_TO_ID[raw]
        items = [r for r, _ in by_class[raw]]
        roots = [root for _, root in by_class[raw]]
        # group numbering follows first member in filepath order -> stable ids
        gnum: dict[int, int] = {}
        for root in roots:
            gnum.setdefault(root, len(gnum))
        sizes = Counter(gnum[r] for r in roots)
        # per-class seed derived from class id keeps classes independent and deterministic
        rng = np.random.RandomState(seed + sum(map(ord, label)))
        split_of = assign_splits([sizes[g] for g in range(len(gnum))], rng)
        for r, root in zip(items, roots):
            g = gnum[root]
            rows.append({
                "filepath": r["filepath"], "raw_class": raw, "label": label,
                "label_index": class_ids().index(label), "split": split_of[g],
                "group_id": f"{label}__g{g:04d}", "phash": r["phash"],
            })
    rows = sorted(rows, key=lambda r: r["filepath"])
    return (rows, conflicts, pairs) if return_conflicts else rows


def write_manifest(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def exact_duplicate_stats(records: list[dict]) -> dict:
    """Byte-identical images (sha1), over all decodable images, any class."""
    groups: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r["status"] == "ok" and r.get("sha1"):
            groups[r["sha1"]].append(r["filepath"])
    dups = [g for g in groups.values() if len(g) > 1]
    cross = [g for g in dups if len({p.split("/")[0] for p in g}) > 1]
    return {"n_exact_duplicate_groups": len(dups),
            "n_images_in_exact_duplicate_groups": sum(len(g) for g in dups),
            "n_exact_duplicate_groups_across_classes": len(cross)}


def _conflict_examples_png(pairs: list[dict], images_dir: Path, out: Path, max_pairs: int = 8) -> None:
    """Side-by-side thumbnails of up to 8 confirmed pairs (evenly spread over the d256 range)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conf = sorted((p for p in pairs if p["confirmed"]), key=lambda p: (p["d256"], p["filepath_a"]))
    if len(conf) > max_pairs:
        idx = np.linspace(0, len(conf) - 1, max_pairs).round().astype(int)
        conf = [conf[i] for i in idx]
    nrows = max(1, len(conf))
    fig, axes = plt.subplots(nrows, 2, figsize=(5.5, nrows * 2.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for row, p in zip(axes, conf):
        for ax, key in zip(row, ("a", "b")):
            with Image.open(images_dir / p[f"filepath_{key}"]) as im:
                im = im.convert("RGB")
                im.thumbnail((200, 200))
                ax.imshow(im)
            ax.set_title(p[f"filepath_{key}"] + (f"\nd64={p['d64']} d256={p['d256']}" if key == "b" else ""),
                         fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def write_report(rows: list[dict], records: list[dict], corrupt: list[str],
                 images_dir: Path, report_dir: Path, threshold: int, seed: int,
                 conflicts: list[list[dict]] | None = None, pairs: list[dict] | None = None,
                 candidate_threshold: int = 10, confirm_threshold: int = 44) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    report_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    ids = class_ids()
    counts = pd.crosstab(df["label"], df["split"]).reindex(index=ids, columns=list(SPLITS), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["n_groups"] = df.groupby("label")["group_id"].nunique().reindex(ids).fillna(0).astype(int)
    counts = counts[["total", "train", "val", "test", "n_groups"]]
    counts.index.name = "class"
    counts.to_csv(report_dir / "class_counts.csv", lineterminator="\n")

    conflicts = conflicts or []
    conflict_clusters = [
        [{"filepath": r["filepath"], "raw_class": r["filepath"].split("/")[0],
          "label": RAW_TO_ID[r["filepath"].split("/")[0]]} for r in c] for c in conflicts]
    with open(report_dir / "label_conflicts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cluster_id", "filepath", "raw_class", "label"])
        for ci, c in enumerate(conflict_clusters):
            for m in c:
                w.writerow([ci, m["filepath"], m["raw_class"], m["label"]])

    pairs = pairs or []
    with open(report_dir / "label_conflict_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filepath_a", "label_a", "filepath_b", "label_b", "d64", "d256", "confirmed"])
        for p in pairs:
            w.writerow([p["filepath_a"], p["label_a"], p["filepath_b"], p["label_b"],
                        p["d64"], p["d256"], p["confirmed"]])
    _conflict_examples_png(pairs, images_dir, report_dir / "label_conflict_examples.png")

    gsize = df.groupby("group_id").size()
    summary = {
        "n_conflict_candidate_pairs": len(pairs),
        "n_conflict_confirmed_pairs": sum(p["confirmed"] for p in pairs),
        "conflict_candidate_threshold": candidate_threshold,
        "conflict_confirm_threshold": confirm_threshold,
        "n_label_conflict_clusters": len(conflict_clusters),
        "n_label_conflict_images": sum(len(c) for c in conflict_clusters),
        "label_conflicts": conflict_clusters,
        **exact_duplicate_stats(records),
        "n_images": int(len(df)),
        "split_counts": {s: int((df["split"] == s).sum()) for s in SPLITS},
        "n_classes": int(df["label"].nunique()),
        "n_groups": int(len(gsize)),
        "n_duplicate_groups": int((gsize > 1).sum()),
        "n_images_in_duplicate_groups": int(gsize[gsize > 1].sum()),
        "n_corrupt": len(corrupt),
        "corrupt_files": sorted(corrupt),
        "phash_hamming_threshold": threshold,
        "seed": seed,
        "split_ratios": RATIOS,
        "smallest_test_class": counts["test"].idxmin() if len(counts) else None,
        "smallest_test_class_count": int(counts["test"].min()) if len(counts) else 0,
    }
    with open(report_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")

    # image size stats over all decodable images
    ok = pd.DataFrame([r for r in records if r["status"] == "ok"])
    stats = pd.DataFrame({
        "stat": ["count", "min", "p5", "median", "mean", "p95", "max"],
        "width": [len(ok), ok.width.min(), ok.width.quantile(.05), ok.width.median(),
                  ok.width.mean(), ok.width.quantile(.95), ok.width.max()],
        "height": [len(ok), ok.height.min(), ok.height.quantile(.05), ok.height.median(),
                   ok.height.mean(), ok.height.quantile(.95), ok.height.max()],
    }) if len(ok) else pd.DataFrame(columns=["stat", "width", "height"])
    stats.to_csv(report_dir / "image_size_stats.csv", index=False, lineterminator="\n")

    # class distribution (stacked by split)
    fig, ax = plt.subplots(figsize=(10, 14))
    names = [ID_TO_INFO[i].display_name for i in ids]
    left = np.zeros(len(ids))
    for s, colr in zip(SPLITS, ("#4c78a8", "#f58518", "#54a24b")):
        vals = counts[s].to_numpy()
        ax.barh(names, vals, left=left, label=s, color=colr)
        left += vals
    ax.invert_yaxis()
    ax.set_xlabel("images")
    ax.set_title("Images per class by split")
    ax.legend()
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(report_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # one sample thumbnail per class
    first = df.drop_duplicates("label").set_index("label")["filepath"]
    present = [i for i in ids if i in first.index]
    cols = 8
    nrows = max(1, -(-len(present) // cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 2.2, nrows * 2.5))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, cid in zip(np.atleast_1d(axes).ravel(), present):
        with Image.open(images_dir / first[cid]) as im:
            im = im.convert("RGB")
            im.thumbnail((160, 160))
            ax.imshow(im)
        ax.set_title(ID_TO_INFO[cid].display_name, fontsize=6, wrap=True)
    fig.tight_layout()
    fig.savefig(report_dir / "sample_grid.png", dpi=150)
    plt.close(fig)
    return summary


def run(zip_path: Path, images_dir: Path, out: Path, report_dir: Path,
        threshold: int = 6, seed: int = 42, candidate_threshold: int = 10,
        confirm_threshold: int = 44) -> dict:
    extract_zip(zip_path, images_dir)
    rels = [p.relative_to(images_dir).as_posix() for p in images_dir.glob("*/*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    records = hash_images(images_dir, rels, out.parent / "phash_cache.csv")
    corrupt = [r["filepath"] for r in records if r["status"] != "ok"]
    rows, conflicts, pairs = build_manifest(records, threshold, seed, True, candidate_threshold, confirm_threshold)
    write_manifest(rows, out)
    return write_report(rows, records, corrupt, images_dir, report_dir, threshold, seed, conflicts, pairs,
                        candidate_threshold, confirm_threshold)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--report-dir", required=True, type=Path)
    ap.add_argument("--threshold", type=int, default=6, help="max pHash Hamming distance for near-duplicates")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conflict-candidate-threshold", type=int, default=10,
                    help="max 64-bit pHash distance for a cross-label pair to be a conflict candidate")
    ap.add_argument("--conflict-confirm-threshold", type=int, default=44,
                    help="max 256-bit pHash distance for a candidate to be confirmed")
    a = ap.parse_args(argv)
    s = run(a.zip, a.images_dir, a.out, a.report_dir, a.threshold, a.seed,
            a.conflict_candidate_threshold, a.conflict_confirm_threshold)
    print(json.dumps({k: v for k, v in s.items() if k not in ("corrupt_files", "label_conflicts")}, indent=2))
    if s["corrupt_files"]:
        print("Corrupt files:", *s["corrupt_files"], sep="\n  ")


if __name__ == "__main__":
    main()
