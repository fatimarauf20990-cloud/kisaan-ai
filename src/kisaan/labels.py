"""Class taxonomy for the PlantCity originals archive (52 classes).

The raw folder names are inconsistent (typos, mixed separators), so the
mapping is an explicit table rather than string munging.
"""
from __future__ import annotations

from dataclasses import dataclass

# (raw folder, crop, condition slug, condition display name)
# condition slug "healthy" marks healthy classes.
_TABLE: tuple[tuple[str, str, str, str], ...] = (
    ("Apple Brown_spot", "Apple", "brown_spot", "Brown spot"),
    ("Apple Normal", "Apple", "healthy", "Healthy"),
    ("Apple black_spot", "Apple", "black_spot", "Black spot"),
    ("Apricot Normal", "Apricot", "healthy", "Healthy"),
    ("Apricot blight leaf disease", "Apricot", "blight", "Blight"),
    ("Apricot shot_hole", "Apricot", "shot_hole", "Shot hole"),
    ("Bean Fungal_leaf disease", "Bean", "fungal_leaf_disease", "Fungal leaf disease"),
    ("Bean Normal leaf", "Bean", "healthy", "Healthy"),
    ("Bean bean rust image", "Bean", "rust", "Rust"),
    ("Bean shot_hole", "Bean", "shot_hole", "Shot hole"),
    ("Cherry Leaf Scorch", "Cherry", "leaf_scorch", "Leaf scorch"),
    ("Cherry Normal leaf", "Cherry", "healthy", "Healthy"),
    ("Cherry brown_spot", "Cherry", "brown_spot", "Brown spot"),
    ("Cherry purple leaf spot", "Cherry", "purple_leaf_spot", "Purple leaf spot"),
    ("Cherry_shot hole disease", "Cherry", "shot_hole", "Shot hole"),
    ("Corn Fungal leaf", "Maize", "fungal_leaf", "Fungal leaf disease"),
    ("Corn Normal leaf", "Maize", "healthy", "Healthy"),
    ("Corn gray leaf spot", "Maize", "gray_leaf_spot", "Gray leaf spot"),
    ("Corn holcus_ leaf spot", "Maize", "holcus_leaf_spot", "Holcus leaf spot"),
    ("Fig Blight_leaf disease", "Fig", "blight", "Blight"),
    ("Fig Brown spot", "Fig", "brown_spot", "Brown spot"),
    ("Fig normal leaf", "Fig", "healthy", "Healthy"),
    ("Fig_rust leaf", "Fig", "rust", "Rust"),
    ("Grape Anthracnose leaf", "Grape", "anthracnose", "Anthracnose"),
    ("Grape Brown spot leaf", "Grape", "brown_spot", "Brown spot"),
    ("Grape Downy mildew leaf", "Grape", "downy_mildew", "Downy mildew"),
    ("Grape Mites_leaf disease", "Grape", "mites", "Mites"),
    ("Grape Normal_leaf", "Grape", "healthy", "Healthy"),
    ("Grape Powdery_mildew leaf", "Grape", "powdery_mildew", "Powdery mildew"),
    ("Grape shot hole leaf disease", "Grape", "shot_hole", "Shot hole"),
    ("Lokat Normal leaf", "Loquat", "healthy", "Healthy"),
    ("lokat Leaf_spot", "Loquat", "leaf_spot", "Leaf spot"),
    ("Pear Black spot _ leaf disease", "Pear", "black_spot", "Black spot"),
    ("Pear Normal _leaf", "Pear", "healthy", "Healthy"),
    ("Pear fire blight", "Pear", "fire_blight", "Fire blight"),
    ("persimmons Brown_spot", "Persimmon", "brown_spot", "Brown spot"),
    ("tomato Fusarium Wilt", "Tomato", "fusarium_wilt", "Fusarium wilt"),
    ("tomato spider mites", "Tomato", "spider_mites", "Spider mites"),
    ("tomato verticillium wilt", "Tomato", "verticillium_wilt", "Verticillium wilt"),
    ("tomato_bacterial_spot", "Tomato", "bacterial_spot", "Bacterial spot"),
    ("tomato_early_blight", "Tomato", "early_blight", "Early blight"),
    ("tomato_healthy_leaf", "Tomato", "healthy", "Healthy"),
    ("tomato_late_blight", "Tomato", "late_blight", "Late blight"),
    ("tomato_leaf_curl", "Tomato", "leaf_curl", "Leaf curl"),
    ("tomato_leaf_miner", "Tomato", "leaf_miner", "Leaf miner"),
    ("tomato_leaf_mold", "Tomato", "leaf_mold", "Leaf mold"),
    ("tomato_septoria_leaf", "Tomato", "septoria_leaf_spot", "Septoria leaf spot"),
    ("Walnut Anthracnose_leaf disease", "Walnut", "anthracnose", "Anthracnose"),
    ("Walnut Blotch_leaf disease", "Walnut", "blotch", "Blotch"),
    ("Walnut Normal_leaf", "Walnut", "healthy", "Healthy"),
    ("Walnut Shot_hole", "Walnut", "shot_hole", "Shot hole"),
    ("Walnut leaf gall mite", "Walnut", "leaf_gall_mite", "Leaf gall mite"),
)

_CROP_DISPLAY = {"Maize": "Maize (corn)"}


@dataclass(frozen=True)
class ClassInfo:
    id: str
    raw_folder: str
    crop: str
    condition: str
    is_healthy: bool
    display_name: str


def _build(row: tuple[str, str, str, str]) -> ClassInfo:
    raw, crop, cond, cond_display = row
    return ClassInfo(
        id=f"{crop.lower()}__{cond}",
        raw_folder=raw,
        crop=crop,
        condition=cond,
        is_healthy=cond == "healthy",
        display_name=f"{_CROP_DISPLAY.get(crop, crop)} — {cond_display}",
    )


CLASSES: tuple[ClassInfo, ...] = tuple(sorted((_build(r) for r in _TABLE), key=lambda c: c.id))
RAW_TO_ID: dict[str, str] = {c.raw_folder: c.id for c in CLASSES}
ID_TO_INFO: dict[str, ClassInfo] = {c.id: c for c in CLASSES}


def class_ids() -> list[str]:
    """Class ids in index order (sorted)."""
    return [c.id for c in CLASSES]
