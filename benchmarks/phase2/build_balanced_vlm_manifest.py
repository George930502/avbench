"""Build clean, deduplicated, balanced, and visually verified `vlm_balanced_canonical.json`.

This script NEVER mutates `results/manifests/vlm_phase1_frozen.json`. Instead it reads the
frozen Phase 1 manifest plus raw datasets under `$AVBENCH_DATA_ROOT` (and streams `lmms-lab/POPE`
from Hugging Face) to produce `results/manifests/vlm_balanced_canonical.json`:

1. `vstar_bench` (191): preserves all 191 items and adds `gt_audit_only.rp_sub_type` in
   `{"da", "rp_dual", "rp_single"}` (`115 / 54 / 22`).
2. `hrbench_4k_v2` (200): deduplicates to the 200 unique `cycle_category == "0"` queries
   (`100 single + 100 cross`) and cyclically balances `25% A / B / C / D` SEPARATELY inside
   `is_ocr_question_only == True` and `is_ocr_question_only == False` (with combined offset so
   the full 200 is also exact 50/50/50/50).
3. `pope_v2` (300): streams HF `lmms-lab/POPE` (`test`), selecting `100 adversarial + 100 popular
   + 100 random` (`50 yes / 50 no` each) with `0` duplicate `(image_source, question)` pairs and
   `<= 2` queries per `image_source` (`>= 150` unique COCO images) saved under
   `$AVBENCH_DATA_ROOT/v2/pope_v2/images/`.
4. `vstar_absent_stress_v2` (200): `100 present + 100 absent` with neutral `inference.id`
   (`vstar_abs_v2_{idx:03d}`) and neutral `inference.category` (`"presence_verification"`),
   expanded `UBIQUITOUS_OBJECTS` exclusion list, and offline `IDEA-Research/grounding-dino-base`
   visual verification rejecting any absent candidate with `max_box_score >= 0.25`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from avbench.core.invariants import assert_no_forbidden_metadata, assert_no_null_or_nonfinite
from avbench.methods.components import MCQ_LETTERS, is_ocr_question_only

# Expanded exclusion list for common/ubiquitous scene objects that frequently co-occur
# unannotated in SA-1B / V*Bench street & indoor photographs (fixes [CORR-1] / P12).
UBIQUITOUS_OBJECTS: frozenset[str] = frozenset(
    {
        "bag",
        "backpack",
        "bench",
        "bicycle",
        "bike",
        "boat",
        "bottle",
        "bottle cap",
        "box",
        "bucket",
        "building",
        "bus",
        "cap",
        "car",
        "cart",
        "chair",
        "clock",
        "coat",
        "cup",
        "cyclist",
        "dog",
        "door",
        "flag",
        "glass",
        "glasses",
        "handbag",
        "hat",
        "helmet",
        "jacket",
        "lamp",
        "light",
        "man",
        "man's cap",
        "motorcycle",
        "pants",
        "people",
        "person",
        "phone",
        "plastic bag",
        "plastic stool",
        "pole",
        "poster",
        "red vehicle",
        "road",
        "scooter",
        "shirt",
        "shoe",
        "shoes",
        "sign",
        "stool",
        "street",
        "street sign",
        "suitcase",
        "sunglasses",
        "table",
        "telephone",
        "trash can",
        "tree",
        "truck",
        "umbrella",
        "vehicle",
        "water bottle",
        "window",
        "woman",
        "woman's handbag",
    }
)

UBIQUITOUS_SUBSTRINGS: tuple[str, ...] = (
    "person",
    "man",
    "woman",
    "people",
    "car",
    "vehicle",
    "truck",
    "bus",
    "bike",
    "bicycle",
    "motorcycle",
    "sign",
    "bag",
    "bottle",
    "umbrella",
    "hat",
    "cap",
    "helmet",
    "chair",
    "table",
    "window",
    "door",
    "tree",
    "building",
    "flag",
    "clock",
    "dog",
    "phone",
    "shirt",
    "jacket",
    "shoe",
    "light",
    "lamp",
    "trash",
    "bucket",
)


def _is_ubiquitous_object(obj_name: str) -> bool:
    norm = " ".join(str(obj_name).strip().lower().split())
    if not norm or norm in UBIQUITOUS_OBJECTS:
        return True
    tokens = set(re.findall(r"[a-z]+", norm))
    return any(sub in tokens for sub in UBIQUITOUS_SUBSTRINGS)


def _rotate_mcq_to_slot(raw_item: dict[str, Any], target_slot: int) -> dict[str, Any]:
    item = copy.deepcopy(raw_item)
    inf = item["inference"]
    gt = item["gt_audit_only"]
    opts = inf.get("options", {})
    if isinstance(opts, dict) and all(lbl in opts for lbl in MCQ_LETTERS):
        orig_ans = str(gt["answer"]).strip().lstrip("(").rstrip(").").strip().upper()[:1]
        if orig_ans in MCQ_LETTERS:
            orig_idx = MCQ_LETTERS.index(orig_ans)
            shift = (target_slot - orig_idx) % 4
            new_opts = {MCQ_LETTERS[(i + shift) % 4]: opts[MCQ_LETTERS[i]] for i in range(4)}
            inf["options"] = {lbl: new_opts[lbl] for lbl in MCQ_LETTERS}
            gt["answer"] = MCQ_LETTERS[target_slot]
            gt["balanced_cycle_slot"] = str(target_slot)
    return item


def build_vstar_v2(v1_vstar: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve all 191 V*Bench items and add `gt_audit_only.rp_sub_type`."""
    out: list[dict[str, Any]] = []
    for raw in v1_vstar:
        item = copy.deepcopy(raw)
        cat = str(item["inference"].get("category", ""))
        n_boxes = len(item["gt_audit_only"].get("bboxes_xywh", []))
        if cat == "direct_attributes":
            rp_sub_type = "da"
        elif n_boxes >= 2:
            rp_sub_type = "rp_dual"
        else:
            rp_sub_type = "rp_single"
        item["gt_audit_only"]["rp_sub_type"] = rp_sub_type
        out.append(item)
    return out


def build_hrbench_4k_v2(v1_hr4k: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate HR-Bench 4K to 200 unique `cycle_category == '0'` items and balance
    25% A/B/C/D separately inside OCR and non-OCR subsets (and exact 50/50/50/50 overall).
    """
    seen: set[tuple[str, str]] = set()
    unique_c0: list[dict[str, Any]] = []
    for raw in v1_hr4k:
        if str(raw["gt_audit_only"].get("cycle_category")) != "0":
            continue
        key = (str(raw["inference"]["image_path"]), str(raw["inference"]["question"]))
        if key in seen:
            continue
        seen.add(key)
        unique_c0.append(raw)

    if len(unique_c0) != 200:
        raise RuntimeError(f"Expected 200 unique cycle_category=='0' HR4K items, got {len(unique_c0)}")

    ocr_items = [x for x in unique_c0 if is_ocr_question_only(x["inference"]["question"])]
    non_ocr_items = [x for x in unique_c0 if not is_ocr_question_only(x["inference"]["question"])]

    balanced_by_id: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(ocr_items):
        slot = idx % 4
        item = _rotate_mcq_to_slot(raw, slot)
        item["gt_audit_only"]["is_ocr_question_only"] = True
        balanced_by_id[str(item["inference"]["id"])] = item

    offset = len(ocr_items) % 4
    for idx, raw in enumerate(non_ocr_items):
        slot = (offset + idx) % 4
        item = _rotate_mcq_to_slot(raw, slot)
        item["gt_audit_only"]["is_ocr_question_only"] = False
        balanced_by_id[str(item["inference"]["id"])] = item

    # Preserve original deterministic order of unique_c0 while keeping balanced slots
    out = [balanced_by_id[str(raw["inference"]["id"])] for raw in unique_c0]
    return out


def build_pope_v2(
    data_root: Path,
    *,
    seed: int = 20261209,
    per_category_per_label: int = 50,
    max_queries_per_image: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream HF `lmms-lab/POPE` (`test`) to build 300 deduplicated POPE items with >=150 unique images."""
    from datasets import load_dataset

    img_dir = data_root / "v2" / "pope_v2" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    ds = load_dataset("lmms-lab/POPE", split="test")

    # Group indices by (category, answer)
    buckets: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for idx in range(len(ds)):
        cat = str(ds[idx]["category"]).strip().lower()
        ans = str(ds[idx]["answer"]).strip().lower()
        if cat in ("adversarial", "popular", "random") and ans in ("yes", "no"):
            buckets[(cat, ans)].append(idx)

    for k in buckets:
        rng.shuffle(buckets[k])

    selected_items: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    img_counts: collections.Counter[str] = collections.Counter()

    # Round-robin across categories and yes/no to maximize unique image coverage
    targets = [
        ("adversarial", "yes"),
        ("adversarial", "no"),
        ("popular", "yes"),
        ("popular", "no"),
        ("random", "yes"),
        ("random", "no"),
    ]
    picked_counts: dict[tuple[str, str], int] = {t: 0 for t in targets}
    cursors: dict[tuple[str, str], int] = {t: 0 for t in targets}

    # Pass 1: try strictly <= 1 query per image; Pass 2: allow up to max_queries_per_image
    for cap in (1, max_queries_per_image):
        progressed = True
        while progressed:
            progressed = False
            for t in targets:
                if picked_counts[t] >= per_category_per_label:
                    continue
                bucket = buckets[t]
                while cursors[t] < len(bucket):
                    row_idx = bucket[cursors[t]]
                    cursors[t] += 1
                    row = ds[row_idx]
                    img_src = str(row["image_source"]).strip()
                    question = str(row["question"]).strip()
                    pair = (img_src, question)
                    if pair in seen_pairs:
                        continue
                    if img_counts[img_src] >= cap:
                        continue

                    rel_path = f"v2/pope_v2/images/{img_src}.jpg"
                    abs_path = data_root / rel_path
                    if not abs_path.exists():
                        pil_img = row["image"]
                        if pil_img.mode != "RGB":
                            pil_img = pil_img.convert("RGB")
                        pil_img.save(abs_path, format="JPEG", quality=95)

                    cat, ans = t
                    item_idx = picked_counts[t]
                    selected_items.append(
                        {
                            "inference": {
                                "id": f"pope_v2_{cat}_{ans}_{item_idx:03d}",
                                "image_path": rel_path,
                                "question": question,
                                "options": ["Yes", "No"],
                                "category": cat,
                            },
                            "gt_audit_only": {
                                "answer": ans,
                                "image_source": img_src,
                                "question_id": str(row.get("question_id", row_idx)),
                            },
                        }
                    )
                    seen_pairs.add(pair)
                    img_counts[img_src] += 1
                    picked_counts[t] += 1
                    progressed = True
                    break

        # Reset cursors for Pass 2 only for unfinished buckets
        for t in targets:
            if picked_counts[t] < per_category_per_label:
                cursors[t] = 0

    for t, cnt in picked_counts.items():
        if cnt != per_category_per_label:
            raise RuntimeError(f"POPE v2 bucket {t} only filled {cnt}/{per_category_per_label}")

    # Deterministic order: adversarial -> popular -> random, interleaved yes/no
    cat_order = {"adversarial": 0, "popular": 1, "random": 2}
    selected_items.sort(key=lambda x: (cat_order[x["inference"]["category"]], x["inference"]["id"]))

    stats = {
        "total_items": len(selected_items),
        "unique_images": len(img_counts),
        "max_queries_per_image": max(img_counts.values()) if img_counts else 0,
        "duplicate_image_question_pairs": len(selected_items) - len(seen_pairs),
    }
    return selected_items, stats


def build_vstar_absent_stress_v2(
    vstar_v2: list[dict[str, Any]],
    data_root: Path,
    *,
    seed: int = 20261209,
    n_present: int = 100,
    n_absent: int = 100,
    gdino_model_id: str = "IDEA-Research/grounding-dino-base",
    gdino_score_threshold: float = 0.25,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 200 clean presence-verification items (100 present + 100 GDINO-verified absent)."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    rng = random.Random(seed)

    # 1. Present items: deterministic selection of 100 unique V*Bench direct_attributes items
    da_items = [x for x in vstar_v2 if x["inference"]["category"] == "direct_attributes"]
    seen_present_imgs: set[str] = set()
    present_pool: list[dict[str, Any]] = []
    for item in da_items:
        p = str(item["inference"]["image_path"])
        objs = item["gt_audit_only"].get("target_objects", [])
        if p in seen_present_imgs or not objs:
            continue
        seen_present_imgs.add(p)
        present_pool.append(item)

    if len(present_pool) < n_present:
        raise RuntimeError(f"Only {len(present_pool)} unique DA items for {n_present} present targets")

    present_selected = present_pool[:n_present]

    # 2. Candidate rare/non-ubiquitous object vocabulary from all V*Bench target_objects
    vocab_set: set[str] = set()
    for item in vstar_v2:
        for obj in item["gt_audit_only"].get("target_objects", []):
            clean_obj = " ".join(str(obj).strip().lower().split())
            if clean_obj and not _is_ubiquitous_object(clean_obj):
                vocab_set.add(clean_obj)
    candidate_vocab = sorted(vocab_set)
    if len(candidate_vocab) < 20:
        raise RuntimeError(f"Candidate rare object vocabulary too small: {len(candidate_vocab)}")

    # 3. Load GroundingDINO for visual verification of absent candidates
    processor = AutoProcessor.from_pretrained(gdino_model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_model_id).to(device)
    model.eval()

    # Build absent items on the same 100 unique images (paired design) or unique V* images
    absent_raw_items: list[dict[str, Any]] = []
    candidates_tested = 0
    candidates_rejected = 0
    max_accepted_score = 0.0
    rejected_examples: list[dict[str, Any]] = []

    for base_item in present_selected:
        rel_path = str(base_item["inference"]["image_path"])
        abs_path = data_root / rel_path
        pil_img = Image.open(abs_path).convert("RGB")
        # Downscale huge images proportionally to max side 1024 for fast GDINO inference
        w, h = pil_img.size
        if max(w, h) > 1024:
            scale = 1024.0 / float(max(w, h))
            pil_img = pil_img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BICUBIC)

        present_objs = {
            " ".join(str(o).strip().lower().split()) for o in base_item["gt_audit_only"].get("target_objects", [])
        }
        q_lower = str(base_item["inference"]["question"]).lower()

        shuffled_vocab = list(candidate_vocab)
        rng.shuffle(shuffled_vocab)

        chosen_obj: str | None = None
        chosen_score: float = 1.0

        for cand in shuffled_vocab[:25]:
            if cand in present_objs or cand in q_lower:
                continue
            candidates_tested += 1
            text_prompt = f"{cand}."
            inputs = processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.0,
                text_threshold=0.0,
                target_sizes=[pil_img.size[::-1]],
            )[0]
            scores = results.get("scores")
            max_score = float(scores.max().item()) if scores is not None and len(scores) > 0 else 0.0

            if max_score >= gdino_score_threshold:
                candidates_rejected += 1
                if len(rejected_examples) < 15:
                    rejected_examples.append(
                        {
                            "image_path": rel_path,
                            "candidate_object": cand,
                            "max_box_score": round(max_score, 4),
                        }
                    )
                continue

            chosen_obj = cand
            chosen_score = max_score
            if max_score > max_accepted_score:
                max_accepted_score = max_score
            break

        if chosen_obj is None:
            raise RuntimeError(f"Could not find a GDINO-clean absent object for {rel_path}")

        absent_raw_items.append(
            {
                "image_path": rel_path,
                "queried_object": chosen_obj,
                "source_vstar_id": str(base_item["inference"]["id"]),
                "bboxes_xywh": [],
                "target_objects": list(base_item["gt_audit_only"].get("target_objects", [])),
                "answer": "no",
                "true_presence": "target_absent",
                "gdino_max_box_score": round(chosen_score, 6),
            }
        )

    del model, processor
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Assemble present + absent, shuffle deterministically so ID order leaks zero label info
    combined_raw: list[dict[str, Any]] = []
    for base_item in present_selected:
        obj = str(base_item["gt_audit_only"]["target_objects"][0]).strip()
        combined_raw.append(
            {
                "image_path": str(base_item["inference"]["image_path"]),
                "queried_object": obj,
                "source_vstar_id": str(base_item["inference"]["id"]),
                "bboxes_xywh": copy.deepcopy(base_item["gt_audit_only"].get("bboxes_xywh", [])),
                "target_objects": copy.deepcopy(base_item["gt_audit_only"].get("target_objects", [])),
                "answer": "yes",
                "true_presence": "target_present",
                "gdino_max_box_score": -1.0,
            }
        )
    combined_raw.extend(absent_raw_items)
    rng.shuffle(combined_raw)

    final_items: list[dict[str, Any]] = []
    for idx, row in enumerate(combined_raw):
        obj = row["queried_object"]
        article = "an" if obj[0].lower() in "aeiou" else "a"
        final_items.append(
            {
                "inference": {
                    "id": f"vstar_abs_v2_{idx:03d}",
                    "image_path": row["image_path"],
                    "question": f"Is there {article} {obj} visible in this image? Answer Yes or No.",
                    "options": ["Yes", "No"],
                    "category": "presence_verification",
                },
                "gt_audit_only": {
                    "answer": row["answer"],
                    "true_presence": row["true_presence"],
                    "bboxes_xywh": row["bboxes_xywh"],
                    "target_objects": row["target_objects"],
                    "queried_object": obj,
                    "source_vstar_id": row["source_vstar_id"],
                    "gdino_max_box_score": row["gdino_max_box_score"],
                },
            }
        )

    rejection_rate = float(candidates_rejected) / float(max(candidates_tested, 1))
    filter_stats = {
        "gdino_model_id": gdino_model_id,
        "score_threshold": gdino_score_threshold,
        "candidate_vocab_size": len(candidate_vocab),
        "candidates_tested": candidates_tested,
        "candidates_rejected": candidates_rejected,
        "rejection_rate": round(rejection_rate, 6),
        "max_accepted_score": round(max_accepted_score, 6),
        "rejected_examples": rejected_examples,
    }
    return final_items, filter_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical balanced VLM manifest")
    parser.add_argument(
        "--v1-manifest",
        type=Path,
        default=Path("results/manifests/vlm_phase1_frozen.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/manifests/vlm_balanced_canonical.json"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")),
    )
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--gdino-threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    v1 = json.loads(args.v1_manifest.read_text(encoding="utf-8"))

    vstar_v2 = build_vstar_v2(v1["benchmarks"]["vstar_bench"])
    hr4k_v2 = build_hrbench_4k_v2(v1["benchmarks"]["hrbench_4k"])
    pope_v2, pope_stats = build_pope_v2(args.data_root, seed=args.seed)
    absent_v2, gdino_stats = build_vstar_absent_stress_v2(
        vstar_v2,
        args.data_root,
        seed=args.seed,
        gdino_score_threshold=args.gdino_threshold,
        device=args.device,
    )

    # Verify strict zero-leakage on EVERY inference payload
    for _bench_name, items in (
        ("vstar_bench", vstar_v2),
        ("hrbench_4k_v2", hr4k_v2),
        ("pope_v2", pope_v2),
        ("vstar_absent_stress_v2", absent_v2),
    ):
        for item in items:
            assert_no_forbidden_metadata(item["inference"])

    # Summaries
    rp_sub_counts = dict(collections.Counter(x["gt_audit_only"]["rp_sub_type"] for x in vstar_v2))
    hr_ocr_ans = dict(
        collections.Counter(x["gt_audit_only"]["answer"] for x in hr4k_v2 if x["gt_audit_only"]["is_ocr_question_only"])
    )
    hr_non_ocr_ans = dict(
        collections.Counter(
            x["gt_audit_only"]["answer"] for x in hr4k_v2 if not x["gt_audit_only"]["is_ocr_question_only"]
        )
    )
    hr_all_ans = dict(collections.Counter(x["gt_audit_only"]["answer"] for x in hr4k_v2))

    manifest_v2: dict[str, Any] = {
        "schema_version": "p2_00_v3_manifest_v2.0",
        "seed": args.seed,
        "zero_leakage_verified": True,
        "built_from_v1": str(args.v1_manifest),
        "pope_v2_stats": pope_stats,
        "vstar_absent_stress_v2_filter_stats": gdino_stats,
        "summary": {
            "vstar_bench": {
                "count": len(vstar_v2),
                "chance_floor": 0.359948,
                "categories": dict(collections.Counter(x["inference"]["category"] for x in vstar_v2)),
                "rp_sub_types": rp_sub_counts,
            },
            "hrbench_4k_v2": {
                "count": len(hr4k_v2),
                "chance_floor": 0.25,
                "categories": dict(collections.Counter(x["inference"]["category"] for x in hr4k_v2)),
                "answer_balance_all": hr_all_ans,
                "answer_balance_ocr": hr_ocr_ans,
                "answer_balance_non_ocr": hr_non_ocr_ans,
                "ocr_count": sum(hr_ocr_ans.values()),
                "non_ocr_count": sum(hr_non_ocr_ans.values()),
            },
            "pope_v2": {
                "count": len(pope_v2),
                "chance_floor": 0.5,
                "yes_count": sum(1 for x in pope_v2 if x["gt_audit_only"]["answer"] == "yes"),
                "no_count": sum(1 for x in pope_v2 if x["gt_audit_only"]["answer"] == "no"),
                "categories": dict(collections.Counter(x["inference"]["category"] for x in pope_v2)),
                "unique_images": pope_stats["unique_images"],
            },
            "vstar_absent_stress_v2": {
                "count": len(absent_v2),
                "chance_floor": 0.5,
                "yes_count": sum(1 for x in absent_v2 if x["gt_audit_only"]["answer"] == "yes"),
                "no_count": sum(1 for x in absent_v2 if x["gt_audit_only"]["answer"] == "no"),
                "inference_categories": dict(collections.Counter(x["inference"]["category"] for x in absent_v2)),
                "true_presence_counts": dict(
                    collections.Counter(x["gt_audit_only"]["true_presence"] for x in absent_v2)
                ),
            },
        },
        "benchmarks": {
            "vstar_bench": vstar_v2,
            "hrbench_4k_v2": hr4k_v2,
            "pope_v2": pope_v2,
            "vstar_absent_stress_v2": absent_v2,
        },
    }

    assert_no_null_or_nonfinite(manifest_v2, path="vlm_balanced_canonical", allow_none=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest_v2, indent=2, ensure_ascii=False)
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes > 1_000_000:
        raise RuntimeError(f"Manifest v2 exceeds 1.0 MB hygiene limit: {size_bytes} bytes")
    args.output.write_text(serialized + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[R1] Wrote {args.output} ({size_bytes:,} bytes) in {elapsed:.1f}s")
    print(f"[R1] POPE v2 stats: {json.dumps(pope_stats)}")
    print(
        f"[R1] V* Absent v2 GDINO stats: {json.dumps({k: v for k, v in gdino_stats.items() if k != 'rejected_examples'})}"
    )
    print(f"[R1] HR4K v2 balance: all={hr_all_ans}, ocr={hr_ocr_ans}, non_ocr={hr_non_ocr_ans}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[R1 ERROR] {exc}", file=sys.stderr)
        raise
