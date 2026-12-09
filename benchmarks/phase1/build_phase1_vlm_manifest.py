"""Materialize canonical, deterministic, zero-leakage Tranche 1B benchmarks & pre-download Qwen2.5-VL-7B.

Runs on a workstation (CPU-only, `CUDA_VISIBLE_DEVICES=""`) to:
1. Ensure lightweight Python dependencies (`accelerate`, `qwen_vl_utils`, `datasets`, `timm`, `einops`)
   are installed in the active `.venv` under `flock $AVBENCH_DATA_ROOT/.venv.lock`.
2. Materialize `$AVBENCH_DATA_ROOT/datasets/tranche1b/` and
   `$AVBENCH_DATA_ROOT/datasets/tranche1b/manifest.json` covering:
   - `vstar_bench` (191 imgs from existing `datasets/vstar_bench`)
   - `hrbench_4k` (400 imgs from HF `DreamMr/HR-Bench` split `hrbench_4k`)
   - `pope` (300 balanced queries from HF `lmms-lab/POPE`: 100 adversarial, 100 popular, 100 random; 50% yes/no)
   - `vstar_absent_stress` (200 balanced yes/no queries on `V*Bench` high-res images: 100 present + 100 absent)
   Strictly separates `inference` fields `{id, image_path, question, options, category}` from
   `gt_audit_only`, verifying every inference record via `assert_no_forbidden_metadata` and
   the entire manifest via `assert_no_null_or_nonfinite`.
3. Pre-download `Qwen/Qwen2.5-VL-7B-Instruct` once into `HF_HOME=$AVBENCH_DATA_ROOT/hf_cache`
   and verify `du -sh $AVBENCH_DATA_ROOT < 40 GB`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from avbench.core.invariants import (
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
    )
except ImportError:
    from verify_scientific_invariants import (
        assert_no_forbidden_metadata,
        assert_no_null_or_nonfinite,
    )

# Common ubiquitous scene objects excluded from being chosen as absent distractors
# in `vstar_absent_stress`, to guarantee high-confidence visual absence.
UBIQUITOUS_OBJECTS = frozenset(
    {
        "person",
        "man",
        "woman",
        "people",
        "car",
        "tree",
        "building",
        "sign",
        "road",
        "street",
        "sky",
        "window",
        "door",
        "chair",
        "table",
        "light",
        "bag",
        "hat",
        "shirt",
        "shoes",
        "glass",
        "bottle",
        "cup",
        "box",
        "flag",
    }
)


def ensure_dependencies(venv_dir: Path, lock_path: Path) -> dict[str, str]:
    """Install missing lightweight packages under `.venv.lock` using uv/pip."""
    required = ["accelerate", "qwen_vl_utils", "datasets", "timm", "einops"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        py_bin = str(venv_dir / "bin" / "python")
        if Path(uv_bin).exists():
            cmd = [
                "flock",
                str(lock_path),
                uv_bin,
                "pip",
                "install",
                "--python",
                py_bin,
                *missing,
            ]
        else:
            cmd = [
                "flock",
                str(lock_path),
                py_bin,
                "-m",
                "pip",
                "install",
                "-q",
                *missing,
            ]
        subprocess.run(cmd, check=True)

    versions: dict[str, str] = {}
    for pkg in required:
        mod = __import__(pkg)
        versions[pkg] = str(getattr(mod, "__version__", "installed"))
    return versions


def parse_vstar_question_and_options(text: str) -> tuple[str, dict[str, str]]:
    """Parse V*Bench `test_questions.jsonl` text into clean question + `{letter: option}`."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    question_lines: list[str] = []
    options: dict[str, str] = {}
    opt_pat = re.compile(r"^\(([A-D])\)\s*(.+)$")
    for ln in lines:
        if ln.lower().startswith("answer with the option"):
            continue
        m = opt_pat.match(ln)
        if m:
            options[m.group(1)] = m.group(2).strip()
        else:
            question_lines.append(ln)
    question = " ".join(question_lines).strip()
    if not question or not options:
        raise ValueError(f"Failed to parse V*Bench prompt: {text!r}")
    return question, options


def build_vstar_bench(vstar_root: Path) -> tuple[list[dict[str, Any]], float]:
    """Build canonical 191-sample `vstar_bench` entries with strict inference/GT separation."""
    q_path = vstar_root / "test_questions.jsonl"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing V*Bench questions file: {q_path}")

    records: list[dict[str, Any]] = []
    chance_terms: list[float] = []

    with q_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_rel = row["image"]
            img_path = (vstar_root / img_rel).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Missing V*Bench image: {img_path}")

            ann_path = img_path.with_suffix(".json")
            if not ann_path.exists():
                raise FileNotFoundError(f"Missing V*Bench annotation JSON: {ann_path}")
            ann = json.loads(ann_path.read_text(encoding="utf-8"))

            question, options = parse_vstar_question_and_options(row["text"])
            answer = str(row["label"]).strip().upper()
            if answer not in options:
                raise ValueError(f"V*Bench answer {answer!r} not in options {list(options)} for {img_rel}")

            bboxes_raw = ann.get("bbox", [])
            bboxes_xywh = [[float(v) for v in b] for b in bboxes_raw]
            target_objects = [str(o).strip() for o in ann.get("target_object", [])]

            inference = {
                "id": f"vstar_{row['question_id']}",
                "image_path": str(img_path),
                "question": question,
                "options": options,
                "category": str(row["category"]),
            }
            assert_no_forbidden_metadata(inference)

            gt_audit_only = {
                "answer": answer,
                "bboxes_xywh": bboxes_xywh,
                "target_objects": target_objects,
            }
            records.append({"inference": inference, "gt_audit_only": gt_audit_only})
            chance_terms.append(1.0 / len(options))

    if len(records) != 191:
        raise ValueError(f"Expected 191 V*Bench records, got {len(records)}")
    chance_floor = float(sum(chance_terms) / len(chance_terms))
    return records, chance_floor


def build_vstar_absent_stress(
    vstar_records: list[dict[str, Any]],
    seed: int = 20261205,
) -> tuple[list[dict[str, Any]], float]:
    """Build deterministic 200-query balanced (100 present + 100 absent) V*Bench stress set."""
    rng = random.Random(seed)

    # Filter pool of unique, visually distinct single-target candidate objects for absent pairing
    obj_to_categories: dict[str, set[str]] = {}
    for rec in vstar_records:
        cat = rec["inference"]["category"]
        for obj in rec["gt_audit_only"]["target_objects"]:
            obj_norm = obj.strip().lower()
            if obj_norm:
                obj_to_categories.setdefault(obj_norm, set()).add(cat)

    distinct_pool = sorted(
        obj
        for obj in obj_to_categories
        if obj not in UBIQUITOUS_OBJECTS and not any(u == tok for u in UBIQUITOUS_OBJECTS for tok in obj.split())
    )

    indices = list(range(len(vstar_records)))
    rng.shuffle(indices)
    present_indices = sorted(indices[:100])
    # Use the remaining 91 + 9 deterministic images for absent queries (100 total)
    absent_indices = sorted(indices[100:] + indices[:9])

    records: list[dict[str, Any]] = []

    # 100 target-present queries
    for k, idx in enumerate(present_indices):
        src = vstar_records[idx]
        target_obj = src["gt_audit_only"]["target_objects"][0]
        inference = {
            "id": f"vstar_stress_present_{k:03d}",
            "image_path": src["inference"]["image_path"],
            "question": f"Is there a {target_obj} visible in this image? Answer Yes or No.",
            "options": ["Yes", "No"],
            "category": "target_present",
        }
        assert_no_forbidden_metadata(inference)
        gt_audit_only = {
            "answer": "yes",
            "bboxes_xywh": src["gt_audit_only"]["bboxes_xywh"],
            "target_objects": src["gt_audit_only"]["target_objects"],
            "queried_object": target_obj,
            "source_vstar_id": src["inference"]["id"],
        }
        records.append({"inference": inference, "gt_audit_only": gt_audit_only})

    # 100 target-absent queries (strictly verified NOT present in image annotations/question/options)
    for k, idx in enumerate(absent_indices):
        src = vstar_records[idx]
        src_cat = src["inference"]["category"]
        src_objs = [o.lower() for o in src["gt_audit_only"]["target_objects"]]
        src_text_blob = " ".join(
            [
                src["inference"]["question"].lower(),
                " ".join(v.lower() for v in src["inference"]["options"].values()),
                " ".join(src_objs),
            ]
        )
        src_tokens = set(re.findall(r"[a-z]+", src_text_blob))

        # Prefer visually distinct object from the OTHER V*Bench category first
        candidates = [
            obj
            for obj in distinct_pool
            if obj not in src_text_blob
            and not (set(re.findall(r"[a-z]+", obj)) & src_tokens)
            and (src_cat not in obj_to_categories[obj])
        ]
        if not candidates:
            candidates = [
                obj
                for obj in distinct_pool
                if obj not in src_text_blob and not (set(re.findall(r"[a-z]+", obj)) & src_tokens)
            ]
        if not candidates:
            raise RuntimeError(f"No valid absent distractor found for {src['inference']['id']}")

        absent_obj = candidates[rng.randrange(len(candidates))]
        inference = {
            "id": f"vstar_stress_absent_{k:03d}",
            "image_path": src["inference"]["image_path"],
            "question": f"Is there a {absent_obj} visible in this image? Answer Yes or No.",
            "options": ["Yes", "No"],
            "category": "target_absent",
        }
        assert_no_forbidden_metadata(inference)
        gt_audit_only = {
            "answer": "no",
            "bboxes_xywh": [],
            "target_objects": src["gt_audit_only"]["target_objects"],
            "queried_object": absent_obj,
            "source_vstar_id": src["inference"]["id"],
        }
        records.append({"inference": inference, "gt_audit_only": gt_audit_only})

    n_yes = sum(1 for r in records if r["gt_audit_only"]["answer"] == "yes")
    n_no = sum(1 for r in records if r["gt_audit_only"]["answer"] == "no")
    if len(records) != 200 or n_yes != 100 or n_no != 100:
        raise ValueError(f"Invalid vstar_absent_stress balance: total={len(records)}, yes={n_yes}, no={n_no}")
    return records, 0.5


def build_hrbench_4k(out_dir: Path, target_count: int = 400) -> tuple[list[dict[str, Any]], float]:
    """Stream HF `DreamMr/HR-Bench` (`hrbench_4k`) and materialize 400 balanced items (200 single + 200 cross)."""
    from datasets import load_dataset

    img_dir = out_dir / "hrbench_4k" / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("DreamMr/HR-Bench", "hrbench_version_split", split="hrbench_4k", streaming=True)
    records: list[dict[str, Any]] = []

    for row in ds:
        # HR-Bench 4K has 4 cyclic permutations ('0','1','2','3') x 100 single + 100 cross = 800 rows.
        # Taking cycle_category in ('0','1') yields 400 exact balanced queries (200 single + 200 cross)
        # covering all 200 unique 4K images while deduplicating on-disk image files by content hash.
        cyc = str(row.get("cycle_category", "0"))
        if cyc not in ("0", "1"):
            continue
        idx = int(row["index"])
        raw_img = row["image"]
        if isinstance(raw_img, str):
            img_bytes = base64.b64decode(raw_img)
            img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]
            img_path = (img_dir / f"hr4k_{img_hash}.jpg").resolve()
            if not img_path.exists():
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(img_path, format="JPEG", quality=95)
        elif isinstance(raw_img, Image.Image):
            buf = io.BytesIO()
            raw_img.convert("RGB").save(buf, format="JPEG", quality=95)
            img_bytes = buf.getvalue()
            img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]
            img_path = (img_dir / f"hr4k_{img_hash}.jpg").resolve()
            if not img_path.exists():
                img_path.write_bytes(img_bytes)
        else:
            raise TypeError(f"Unsupported HR-Bench image type: {type(raw_img)}")

        options = {
            "A": str(row["A"]).strip(),
            "B": str(row["B"]).strip(),
            "C": str(row["C"]).strip(),
            "D": str(row["D"]).strip(),
        }
        answer = str(row["answer"]).strip().upper()
        if answer not in options:
            raise ValueError(f"Invalid HR-Bench answer {answer!r} for index {idx}")

        inference = {
            "id": f"hrbench4k_{idx:04d}",
            "image_path": str(img_path),
            "question": str(row["question"]).strip(),
            "options": options,
            "category": str(row["category"]).strip(),
        }
        assert_no_forbidden_metadata(inference)

        gt_audit_only = {
            "answer": answer,
            "cycle_category": cyc,
        }
        records.append({"inference": inference, "gt_audit_only": gt_audit_only})
        if len(records) >= target_count:
            break

    if len(records) != target_count:
        raise ValueError(f"Expected {target_count} HR-Bench 4K records, got {len(records)}")
    return records, 0.25


def build_pope_300(out_dir: Path) -> tuple[list[dict[str, Any]], float]:
    """Stream HF `lmms-lab/POPE` and materialize 300 balanced queries (100 adv/pop/rand, 50% yes/no)."""
    from datasets import load_dataset

    img_dir = out_dir / "pope" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("lmms-lab/POPE", "default", split="test", streaming=True)
    target_cats = ("adversarial", "popular", "random")
    quotas: dict[tuple[str, str], int] = {(c, a): 50 for c in target_cats for a in ("yes", "no")}
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {k: [] for k in quotas}

    for row in ds:
        cat = str(row["category"]).strip().lower()
        ans = str(row["answer"]).strip().lower()
        key = (cat, ans)
        if key not in quotas or len(buckets[key]) >= quotas[key]:
            if all(len(buckets[k]) >= quotas[k] for k in quotas):
                break
            continue

        img_src = str(row["image_source"]).strip()
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", img_src)
        img_path = (img_dir / f"{safe_name}.jpg").resolve()
        if not img_path.exists():
            im = row["image"]
            if not isinstance(im, Image.Image):
                raise TypeError(f"Unexpected POPE image type: {type(im)}")
            im.convert("RGB").save(img_path, format="JPEG", quality=95)

        inference = {
            "id": f"pope_{cat}_{row['id']}",
            "image_path": str(img_path),
            "question": str(row["question"]).strip(),
            "options": ["Yes", "No"],
            "category": cat,
        }
        assert_no_forbidden_metadata(inference)

        gt_audit_only = {
            "answer": ans,
            "image_source": img_src,
            "question_id": str(row["question_id"]),
        }
        buckets[key].append({"inference": inference, "gt_audit_only": gt_audit_only})

    records: list[dict[str, Any]] = []
    for cat in target_cats:
        for ans in ("yes", "no"):
            items = buckets[(cat, ans)]
            if len(items) != 50:
                raise ValueError(f"POPE quota unmet for ({cat}, {ans}): got {len(items)}")
            records.extend(items)

    if len(records) != 300:
        raise ValueError(f"Expected 300 POPE records, got {len(records)}")
    return records, 0.5


def predownload_qwen25_vl(hf_home: Path) -> str:
    """Pre-download `Qwen/Qwen2.5-VL-7B-Instruct` once into HF_HOME."""
    os.environ["HF_HOME"] = str(hf_home)
    from huggingface_hub import snapshot_download

    hf_home.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        cache_dir=str(hf_home / "hub"),
    )
    return str(local_dir)


def get_dir_size_gb(path: Path) -> float:
    """Return `du -sb` in GiB (base-1024^3) for storage hygiene verification."""
    out = subprocess.check_output(["du", "-sb", str(path)], text=True).strip()
    n_bytes = int(out.split()[0])
    return n_bytes / (1024.0**3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical Tranche 1B benchmarks & Qwen2.5-VL-7B cache.")
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=Path(os.environ.get("AVBENCH_DATA_ROOT", "./data")),
        help="Experiment data root directory (defaults to $AVBENCH_DATA_ROOT).",
    )
    parser.add_argument(
        "--skip-model-download",
        action="store_true",
        help="Skip Qwen/Qwen2.5-VL-7B-Instruct pre-download.",
    )
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()

    exp_root = args.exp_root.resolve()
    venv_dir = exp_root / ".venv"
    lock_path = exp_root / ".venv.lock"
    hf_home = exp_root / "hf_cache"
    out_dir = exp_root / "datasets" / "tranche1b"
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HOME"] = str(hf_home)

    print("[1/5] Verifying Python dependencies under .venv.lock...", flush=True)
    dep_versions = ensure_dependencies(venv_dir, lock_path)
    print(f"      Dependencies ready: {dep_versions}", flush=True)

    print("[2/5] Materializing vstar_bench (191) and vstar_absent_stress (200)...", flush=True)
    vstar_records, vstar_chance = build_vstar_bench(exp_root / "datasets" / "vstar_bench")
    stress_records, stress_chance = build_vstar_absent_stress(vstar_records, seed=args.seed)

    print("[3/5] Materializing hrbench_4k (400) from DreamMr/HR-Bench...", flush=True)
    hr_records, hr_chance = build_hrbench_4k(out_dir, target_count=400)

    print("[4/5] Materializing pope (300 balanced) from lmms-lab/POPE...", flush=True)
    pope_records, pope_chance = build_pope_300(out_dir)

    model_snapshot_path = "skipped"
    if not args.skip_model_download:
        print("[5/5] Pre-downloading Qwen/Qwen2.5-VL-7B-Instruct into hf_cache...", flush=True)
        model_snapshot_path = predownload_qwen25_vl(hf_home)
        print(f"      Cached at: {model_snapshot_path}", flush=True)

    # Clean any transient HF datasets cache to keep NVMe lean
    ds_cache = hf_home / "datasets"
    if ds_cache.exists():
        shutil.rmtree(ds_cache, ignore_errors=True)

    disk_gb = get_dir_size_gb(exp_root)
    print(f"[DISK] {exp_root} total size = {disk_gb:.2f} GiB (limit < 40.0 GiB)", flush=True)
    if disk_gb >= 40.0:
        raise RuntimeError(f"Storage hygiene violation: {exp_root} is {disk_gb:.2f} GiB >= 40.0 GiB")

    manifest: dict[str, Any] = {
        "schema_version": "tranche1b_v1.0",
        "seed": args.seed,
        "zero_leakage_verified": True,
        "dependencies": dep_versions,
        "qwen25_vl_7b_snapshot": model_snapshot_path,
        "remote_exp_root_gib": round(disk_gb, 3),
        "summary": {
            "vstar_bench": {
                "count": len(vstar_records),
                "chance_floor": round(vstar_chance, 6),
                "categories": {
                    c: sum(1 for r in vstar_records if r["inference"]["category"] == c)
                    for c in sorted({r["inference"]["category"] for r in vstar_records})
                },
            },
            "hrbench_4k": {
                "count": len(hr_records),
                "chance_floor": round(hr_chance, 6),
                "categories": {
                    c: sum(1 for r in hr_records if r["inference"]["category"] == c)
                    for c in sorted({r["inference"]["category"] for r in hr_records})
                },
            },
            "pope": {
                "count": len(pope_records),
                "chance_floor": round(pope_chance, 6),
                "yes_count": sum(1 for r in pope_records if r["gt_audit_only"]["answer"] == "yes"),
                "no_count": sum(1 for r in pope_records if r["gt_audit_only"]["answer"] == "no"),
                "categories": {
                    c: sum(1 for r in pope_records if r["inference"]["category"] == c)
                    for c in sorted({r["inference"]["category"] for r in pope_records})
                },
            },
            "vstar_absent_stress": {
                "count": len(stress_records),
                "chance_floor": round(stress_chance, 6),
                "yes_count": sum(1 for r in stress_records if r["gt_audit_only"]["answer"] == "yes"),
                "no_count": sum(1 for r in stress_records if r["gt_audit_only"]["answer"] == "no"),
                "categories": {
                    c: sum(1 for r in stress_records if r["inference"]["category"] == c)
                    for c in sorted({r["inference"]["category"] for r in stress_records})
                },
            },
        },
        "benchmarks": {
            "vstar_bench": vstar_records,
            "hrbench_4k": hr_records,
            "pope": pope_records,
            "vstar_absent_stress": stress_records,
        },
    }

    # Final verification gates: zero forbidden metadata in inference, zero None/NaN/Inf anywhere
    for bname, recs in manifest["benchmarks"].items():
        for rec in recs:
            assert_no_forbidden_metadata(rec["inference"])
        if not recs:
            raise ValueError(f"Empty benchmark: {bname}")
    assert_no_null_or_nonfinite(manifest)

    manifest_path = out_dir / "manifest.json"
    serialized = json.dumps(manifest, indent=2, ensure_ascii=False)
    manifest_sha256 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    manifest["manifest_sha256_prefix"] = manifest_sha256
    assert_no_null_or_nonfinite(manifest)

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Manifest written to {manifest_path} (sha256={manifest_sha256})", flush=True)
    print(json.dumps(manifest["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
