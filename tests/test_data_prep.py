import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kisaan import data_prep
from kisaan.labels import RAW_TO_ID

FOLDERS = ["Apple Normal", "Apple black_spot", "Corn gray leaf spot"]


def _img(seed: int) -> Image.Image:
    """Smooth random image so pHash is stable under small perturbations."""
    rng = np.random.RandomState(seed)
    small = (rng.rand(8, 8, 3) * 255).astype("uint8")
    return Image.fromarray(small).resize((128, 128), Image.BICUBIC)


def _jpg(path_in_zip: str, im: Image.Image, zf: zipfile.ZipFile, tmp: Path):
    p = tmp / "x.jpg"
    im.save(p, quality=95)
    zf.write(p, path_in_zip)


@pytest.fixture
def synth_zip(tmp_path):
    zp = tmp_path / "s.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        seed = 0
        for folder in FOLDERS:
            for k in range(20):
                seed += 1
                _jpg(f"test/{folder}/{k}.jpg", _img(seed), zf, tmp_path)
        base = _img(1000)
        _jpg("test/Apple Normal/dup_a.jpg", base, zf, tmp_path)
        _jpg("test/Apple Normal/dup_b.jpg", base, zf, tmp_path)  # exact
        arr = np.asarray(_img(2000)).astype(int)
        _jpg("test/Apple black_spot/near_a.jpg", Image.fromarray(arr.astype("uint8")), zf, tmp_path)
        arr[:4, :4] += 10  # tiny change
        _jpg("test/Apple black_spot/near_b.jpg", Image.fromarray(arr.clip(0, 255).astype("uint8")), zf, tmp_path)
        zf.writestr("test/Corn gray leaf spot/bad.jpg", b"not an image")
    return zp


def _run(zp, root, name="a"):
    out = root / name / "manifest.csv"
    s = data_prep.run(zp, root / "images", out, root / name / "eda")
    return s, out


def _read(out):
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


def test_pipeline(synth_zip, tmp_path):
    s, out = _run(synth_zip, tmp_path)
    rows = _read(out)
    assert list(rows[0].keys()) == ["filepath", "raw_class", "label", "label_index", "split", "group_id", "phash"]
    assert [r["filepath"] for r in rows] == sorted(r["filepath"] for r in rows)
    by = {r["filepath"]: r for r in rows}
    # corrupt excluded and reported
    assert "Corn gray leaf spot/bad.jpg" not in by
    assert s["corrupt_files"] == ["Corn gray leaf spot/bad.jpg"]
    # duplicates share group and split
    for a, b in [("Apple Normal/dup_a.jpg", "Apple Normal/dup_b.jpg"),
                 ("Apple black_spot/near_a.jpg", "Apple black_spot/near_b.jpg")]:
        assert by[a]["group_id"] == by[b]["group_id"]
        assert by[a]["split"] == by[b]["split"]
    assert s["n_duplicate_groups"] == 2
    # no group spans splits
    splits_per_group = {}
    for r in rows:
        splits_per_group.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in splits_per_group.values())
    # labels
    for r in rows:
        assert r["label"] == RAW_TO_ID[r["raw_class"]]
    # all splits present per class, roughly 70/15/15
    for folder in FOLDERS:
        sp = [r["split"] for r in rows if r["raw_class"] == folder]
        assert {"train", "val", "test"} <= set(sp)
        assert 0.6 <= sp.count("train") / len(sp) <= 0.8
    # report files
    eda = tmp_path / "a" / "eda"
    for f in ["class_counts.csv", "split_summary.json", "class_distribution.png",
              "image_size_stats.csv", "sample_grid.png"]:
        assert (eda / f).is_file()
    assert json.loads((eda / "split_summary.json").read_text())["n_corrupt"] == 1


def test_deterministic(synth_zip, tmp_path):
    _, o1 = _run(synth_zip, tmp_path, "a")
    _, o2 = _run(synth_zip, tmp_path / "other", "b")  # fresh extraction, no cache
    assert o1.read_bytes() == o2.read_bytes()
    _, o3 = _run(synth_zip, tmp_path, "c")  # warm cache path (shared images dir)
    assert o1.read_bytes() == o3.read_bytes()


def test_zip_slip_rejected(tmp_path):
    for bad in ["../evil.jpg", "test/../../evil.jpg", "/abs/evil.jpg", "C:/evil.jpg"]:
        zp = tmp_path / "bad.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr(bad, b"x")
        with pytest.raises(ValueError):
            data_prep.extract_zip(zp, tmp_path / "img")
    assert not (tmp_path / "evil.jpg").exists()


def test_cross_class_duplicates_excluded(synth_zip, tmp_path):
    # same image filed under two different classes (byte-identical)
    shared = _img(5000)
    with zipfile.ZipFile(synth_zip, "a") as zf:
        _jpg("test/Apple Normal/xdup.jpg", shared, zf, tmp_path)
        _jpg("test/Corn gray leaf spot/xdup.jpg", shared, zf, tmp_path)
    s, out = _run(synth_zip, tmp_path)
    paths = {r["filepath"] for r in _read(out)}
    assert "Apple Normal/xdup.jpg" not in paths and "Corn gray leaf spot/xdup.jpg" not in paths
    assert s["n_label_conflict_clusters"] == 1 and s["n_label_conflict_images"] == 2
    cluster = s["label_conflicts"][0]
    assert {m["filepath"] for m in cluster} == {"Apple Normal/xdup.jpg", "Corn gray leaf spot/xdup.jpg"}
    assert len({m["label"] for m in cluster}) == 2
    assert s["n_exact_duplicate_groups_across_classes"] == 1
    assert s["n_exact_duplicate_groups"] == 2  # the within-class dup_a/dup_b pair too
    csv_path = tmp_path / "a" / "eda" / "label_conflicts.csv"
    assert csv_path.read_text().count("xdup.jpg") == 2
    # the saved summary carries the same information
    saved = json.loads((tmp_path / "a" / "eda" / "split_summary.json").read_text())
    assert saved["n_label_conflict_images"] == 2


def test_group_near_duplicates_matches_bruteforce_and_is_fast():
    import time
    rng = np.random.RandomState(0)
    n = 10000
    hashes = [int(x) for x in rng.randint(0, 2**63, size=n, dtype=np.int64).astype(np.uint64) * np.uint64(2)
              + rng.randint(0, 2, size=n).astype(np.uint64)]
    for k in range(0, 200, 2):  # plant near-duplicates (flip 3 bits)
        hashes[k + 1] = hashes[k] ^ 0b10101
    t0 = time.perf_counter()
    roots = data_prep.group_near_duplicates(hashes, 6)
    elapsed = time.perf_counter() - t0
    print(f"group_near_duplicates n={n}: {elapsed:.2f}s")
    assert elapsed < 30
    assert all(roots[k + 1] == roots[k] == k for k in range(0, 200, 2))
    small = hashes[:150]
    brute = list(range(150))
    for i in range(150):
        for j in range(i + 1, 150):
            if (small[i] ^ small[j]).bit_count() <= 6:
                a, b = brute[j], brute[i]
                lo = min(a, b)
                brute = [lo if v in (a, b) else v for v in brute]
    # compare partitions
    r_small = data_prep.group_near_duplicates(small, 6)
    assert [r_small[i] == r_small[j] for i in range(150) for j in range(i)] == \
           [brute[i] == brute[j] for i in range(150) for j in range(i)]


def _rec(path, h64, h256):
    return {"filepath": path, "phash": f"{h64:016x}", "phash256": f"{h256:064x}", "status": "ok"}


def test_two_stage_conflicts_injected_hashes():
    base64, base256 = 0x0F0F0F0F0F0F0F0F, (1 << 200) - 12345
    far256 = base256 ^ ((1 << 100) - 1)  # 100 bits apart in the 256-bit hash
    items = sorted([
        _rec("Apple Normal/a.jpg", base64, base256),
        _rec("Corn gray leaf spot/a.jpg", base64 ^ 0b1, base256 ^ 0b111),          # same photo: confirmed
        _rec("Apple black_spot/b.jpg", base64 ^ (0b11111 << 20), far256),            # d64=5, d256 large: rejected
        _rec("Apple Normal/c.jpg", base64 ^ (0b1 << 50), base256 ^ 0b1),             # same label as a; also close to corn
    ], key=lambda r: r["filepath"])
    clusters, pairs = data_prep.find_label_conflicts(items, 10, 44)
    by = {(p["filepath_a"], p["filepath_b"]): p for p in pairs}
    assert by[("Apple Normal/a.jpg", "Corn gray leaf spot/a.jpg")]["confirmed"]
    rejected = [p for p in pairs if not p["confirmed"]]
    assert rejected and all(p["d256"] > 44 and p["d64"] <= 10 for p in rejected)
    assert len(clusters) == 1
    # only endpoints of confirmed pairs; the rejected black_spot image is not pulled in
    assert {r["filepath"] for r in clusters[0]} == {
        "Apple Normal/a.jpg", "Apple Normal/c.jpg", "Corn gray leaf spot/a.jpg"}
    assert not any(p["confirmed"] for p in pairs if "Apple black_spot/b.jpg" in (p["filepath_a"], p["filepath_b"]))
    # the confirmation threshold decides: widen it and the black_spot image joins
    clusters2, _ = data_prep.find_label_conflicts(items, 10, 120)
    assert len(clusters2) == 1 and len(clusters2[0]) == 4


def test_similar_layout_not_excluded_pipeline(synth_zip, tmp_path):
    shared = _img(5000)
    with zipfile.ZipFile(synth_zip, "a") as zf:
        _jpg("test/Apple Normal/xdup.jpg", shared, zf, tmp_path)
        _jpg("test/Corn gray leaf spot/xdup.jpg", shared, zf, tmp_path)
    s, out = _run(synth_zip, tmp_path)
    assert s["n_conflict_confirmed_pairs"] == 1
    assert s["n_conflict_candidate_pairs"] >= 1
    assert s["conflict_candidate_threshold"] == 10 and s["conflict_confirm_threshold"] == 44
    eda = tmp_path / "a" / "eda"
    assert (eda / "label_conflict_examples.png").is_file()
    rows = list(csv.DictReader(open(eda / "label_conflict_pairs.csv", newline="")))
    assert list(rows[0].keys()) == ["filepath_a", "label_a", "filepath_b", "label_b", "d64", "d256", "confirmed"]
    assert sum(r["confirmed"] == "True" for r in rows) == 1
