"""
Prepare the 40-image COCO 2017 validation subset used throughout the paper.

Stratifies images into six content complexity tiers (T1-T6) based on
annotated object instance counts and distinct category counts per image.
Maximizes category diversity within each tier and avoids near-duplicate
category mixes.

Tier definitions (Appendix A.1.3):
  T1:  1 object,   1 category
  T2:  2 objects,   1-2 categories
  T3:  3-4 objects, 2-3 categories
  T4:  5-7 objects, 2-5 categories
  T5:  8-11 objects, 3-7 categories
  T6:  12-16 objects, 4-10 categories
"""

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import config


# Tier definitions: (min_objects, max_objects, min_categories, max_categories)
TIER_DEFS = {
    "T1": (1, 1, 1, 1),
    "T2": (2, 2, 1, 2),
    "T3": (3, 4, 2, 3),
    "T4": (5, 7, 2, 5),
    "T5": (8, 11, 3, 7),
    "T6": (12, 16, 4, 10),
}

IMAGES_PER_TIER = 7   # ~40 images total (6 tiers * ~7 ≈ 42, we trim to 40)
TARGET_TOTAL = 40


def load_coco_annotations(annotation_path: str) -> Tuple[Dict, Dict, Dict]:
    """
    Load COCO annotations and compute per-image statistics.

    Returns:
      - image_info: {image_id: {"file_name": ..., "width": ..., "height": ...}}
      - image_stats: {image_id: {"n_objects": int, "n_categories": int,
                                  "category_ids": set}}
      - category_names: {category_id: name}
    """
    with open(annotation_path) as f:
        coco = json.load(f)

    image_info = {img["id"]: img for img in coco["images"]}
    category_names = {cat["id"]: cat["name"] for cat in coco["categories"]}

    # Count objects and categories per image
    image_objects = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        image_objects[ann["image_id"]].append(ann["category_id"])

    image_stats = {}
    for img_id, cat_list in image_objects.items():
        image_stats[img_id] = {
            "n_objects": len(cat_list),
            "n_categories": len(set(cat_list)),
            "category_ids": set(cat_list),
        }

    return image_info, image_stats, category_names


def assign_tiers(
    image_stats: Dict,
) -> Dict[str, List[int]]:
    """
    Assign images to complexity tiers based on object/category counts.
    Returns {tier_name: [image_id, ...]}.
    """
    tier_candidates = defaultdict(list)

    for img_id, stats in image_stats.items():
        n_obj = stats["n_objects"]
        n_cat = stats["n_categories"]
        for tier_name, (min_o, max_o, min_c, max_c) in TIER_DEFS.items():
            if min_o <= n_obj <= max_o and min_c <= n_cat <= max_c:
                tier_candidates[tier_name].append(img_id)
                break  # assign to first matching tier

    return tier_candidates


def select_diverse_subset(
    candidates: List[int],
    image_stats: Dict,
    n: int,
    seed: int = 42,
) -> List[int]:
    """
    Select n images from candidates that maximize category diversity
    and avoid near-duplicate category mixes.
    """
    if len(candidates) <= n:
        return candidates

    rng = random.Random(seed)

    # Greedy selection: pick images that add the most new categories
    selected = []
    seen_categories = set()
    seen_cat_tuples = set()

    # Shuffle to break ties randomly
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    # First pass: maximize category diversity
    remaining = list(shuffled)
    while len(selected) < n and remaining:
        best_img = None
        best_new = -1
        for img_id in remaining:
            cats = image_stats[img_id]["category_ids"]
            new_cats = len(cats - seen_categories)
            if new_cats > best_new:
                best_new = new_cats
                best_img = img_id

        if best_img is not None:
            cat_tuple = tuple(sorted(image_stats[best_img]["category_ids"]))
            if cat_tuple not in seen_cat_tuples:
                selected.append(best_img)
                seen_categories.update(image_stats[best_img]["category_ids"])
                seen_cat_tuples.add(cat_tuple)
            remaining.remove(best_img)
        else:
            break

    # Fill remaining slots if needed
    for img_id in remaining:
        if len(selected) >= n:
            break
        if img_id not in selected:
            selected.append(img_id)

    return selected[:n]


def prepare_dataset(
    annotation_path: str = config.COCO_ANNOTATION,
    output_dir: str = None,
    seed: int = 42,
) -> Dict:
    """
    Main entry point: prepare the 40-image subset.

    Returns metadata dict with tier assignments and statistics.
    """
    if output_dir is None:
        output_dir = os.path.join(config.DATA_DIR, "coco_subset")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading COCO annotations from {annotation_path} ...")
    image_info, image_stats, category_names = load_coco_annotations(annotation_path)

    print("Assigning images to tiers ...")
    tier_candidates = assign_tiers(image_stats)

    # Select diverse subsets per tier
    per_tier = TARGET_TOTAL // len(TIER_DEFS)  # 6 tiers -> ~6-7 per tier
    remainder = TARGET_TOTAL - per_tier * len(TIER_DEFS)

    metadata = {
        "tiers": {},
        "images": [],
        "total": 0,
    }

    all_selected = []
    for i, (tier_name, candidates) in enumerate(sorted(tier_candidates.items())):
        n = per_tier + (1 if i < remainder else 0)
        selected = select_diverse_subset(candidates, image_stats, n, seed=seed)
        metadata["tiers"][tier_name] = {
            "candidates": len(candidates),
            "selected": len(selected),
            "image_ids": selected,
        }
        print(
            f"  {tier_name}: {len(candidates)} candidates -> {len(selected)} selected"
        )
        all_selected.extend([(img_id, tier_name) for img_id in selected])

    # Build per-image metadata
    for img_id, tier in all_selected:
        info = image_info.get(img_id, {})
        stats = image_stats.get(img_id, {})
        entry = {
            "image_id": img_id,
            "tier": tier,
            "file_name": info.get("file_name", ""),
            "n_objects": stats.get("n_objects", 0),
            "n_categories": stats.get("n_categories", 0),
            "categories": [
                category_names[c] for c in sorted(stats.get("category_ids", []))
            ],
        }
        metadata["images"].append(entry)

    metadata["total"] = len(metadata["images"])

    # Save metadata
    meta_path = os.path.join(output_dir, "subset_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")
    print(f"Total images selected: {metadata['total']}")

    # Optionally copy selected images to subset directory
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    copied = 0
    for entry in metadata["images"]:
        src = os.path.join(config.COCO_IMAGE_DIR, entry["file_name"])
        dst = os.path.join(img_dir, entry["file_name"])
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1
    if copied:
        print(f"Copied {copied} images to {img_dir}")

    return metadata


def load_subset_metadata(
    meta_path: str = None,
) -> Dict:
    """Load previously prepared subset metadata."""
    if meta_path is None:
        meta_path = os.path.join(config.DATA_DIR, "coco_subset", "subset_metadata.json")
    with open(meta_path) as f:
        return json.load(f)


if __name__ == "__main__":
    config.ensure_dirs()
    prepare_dataset()
