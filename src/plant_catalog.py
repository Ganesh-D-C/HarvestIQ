"""
Strict 13-Crop Plant Catalog and Capability Registry for HarvestIQ.

Supports ONLY the 13 validated PlantDoc crop species (27 categories:
17 disease classes + 10 healthy/general leaf classes).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.disease_guide import DISEASE_GUIDE

_SUPPORTED_SPECIES_DEFS = [
    ("Apple", "Apple_leaf", ["Apple_Scab_Leaf", "Apple_rust_leaf"]),
    ("Bell Pepper", "Bell_pepper_leaf", ["Bell_pepper_leaf_spot"]),
    ("Blueberry", "Blueberry_leaf", []),
    ("Cherry", "Cherry_leaf", []),
    ("Corn", None, ["Corn_Gray_leaf_spot", "Corn_leaf_blight", "Corn_rust_leaf"]),
    ("Grape", "grape_leaf", ["grape_leaf_black_rot"]),
    ("Peach", "Peach_leaf", []),
    ("Potato", None, ["Potato_leaf_early_blight", "Potato_leaf_late_blight"]),
    ("Raspberry", "Raspberry_leaf", []),
    ("Soybean", "Soyabean_leaf", []),
    ("Squash", None, ["Squash_Powdery_mildew_leaf"]),
    ("Strawberry", "Strawberry_leaf", []),
    ("Tomato", "Tomato_leaf", [
        "Tomato_Early_blight_leaf",
        "Tomato_Septoria_leaf_spot",
        "Tomato_leaf_bacterial_spot",
        "Tomato_leaf_late_blight",
        "Tomato_leaf_mosaic_virus",
        "Tomato_leaf_yellow_virus",
        "Tomato_mold_leaf",
    ]),
]


def _slugify(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _build_plant_catalog() -> List[dict]:
    catalog: List[dict] = []
    for name, healthy_cls, disease_classes in _SUPPORTED_SPECIES_DEFS:
        all_classes = ([healthy_cls] if healthy_cls else []) + list(disease_classes)
        verified_all = [c for c in all_classes if c in DISEASE_GUIDE]
        verified_diseases = [c for c in disease_classes if c in DISEASE_GUIDE]

        catalog.append({
            "id": _slugify(name),
            "name": name,
            "category": "Supported Crops",
            "plant_selection_available": True,
            "plant_identification_available": len(verified_all) > 0,
            "disease_model_available": len(verified_all) > 0,
            "healthy_category": healthy_cls if healthy_cls in DISEASE_GUIDE else "",
            "validated_disease_categories": verified_diseases,
            "validated_all_categories": verified_all,
            "validated_disease_count": len(verified_diseases),
        })
    return catalog


PLANT_SPECIES_CATALOG: List[dict] = _build_plant_catalog()
PLANT_BY_ID: Dict[str, dict] = {item["id"]: item for item in PLANT_SPECIES_CATALOG}
PLANT_BY_NAME_LOWER: Dict[str, dict] = {item["name"].lower(): item for item in PLANT_SPECIES_CATALOG}
UNIQUE_PLANT_COUNT: int = len(PLANT_SPECIES_CATALOG)

SUPPORTED_AI_SPECIES: List[str] = [item["name"] for item in PLANT_SPECIES_CATALOG]


def resolve_plant_species(value: Optional[str]) -> Optional[dict]:
    """Resolve a submitted plant name or slug against the 13 supported species."""
    if not value or not isinstance(value, str):
        return None
    norm = value.strip().lower()
    if not norm:
        return None
    return PLANT_BY_NAME_LOWER.get(norm) or PLANT_BY_ID.get(_slugify(norm))


def get_plant_catalog_summary() -> dict:
    """Return the strict 13-species catalog and capability summary."""
    return {
        "unique_species_count": UNIQUE_PLANT_COUNT,
        "ai_supported_species_count": len(SUPPORTED_AI_SPECIES),
        "ai_supported_species": SUPPORTED_AI_SPECIES,
        "species": PLANT_SPECIES_CATALOG,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(get_plant_catalog_summary(), indent=2))
