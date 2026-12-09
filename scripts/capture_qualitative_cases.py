#!/usr/bin/env python3
"""Lightweight qualitative case-study replay for Phase 1 static diagnostic figures.

Captures authentic per-sample predicted bounding boxes, search trajectories, pass counts,
and deterministic greedy (`do_sample=False`) answers on a small curated candidate pool
(~24 images from `results/manifests/vlm_phase1_frozen.json`) across:
  - Stage 1: Qwen/Qwen2.5-VL-7B-Instruct (Native Passive, U2 Re-Tokenization 3-way control,
             ViCrop rel_att, ZoomEye tree search)
  - Stage 2: inclusionAI/ZwZ-7B (Single-pass no-CoT + U5 tiny GT counterfactual masking)
  - Stage 3: ChenShawn/DeepEyes-7B (RL multi-turn zoom rollout + crop-only context-loss check)

Strict governance & safety notes:
  - TIER1_FUNCTIONAL_ONLY: NEVER used for U1 latency/energy reporting (all quantitative
    metrics in Phase 1 figures come strictly from verified `results/**/*.json`).
  - Loads ONLY ONE 7B model at a time in bfloat16 (~16-18 GB VRAM), checks free VRAM via
    `nvidia-smi` before each stage, and explicitly releases CUDA memory between stages.
  - Zero personal/local absolute paths; resolves dataset root via `$AVBENCH_DATA_ROOT`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from avbench.core.profiling import release_cuda_memory

POOL_A_DA_IDS = [
    "vstar_55",
    "vstar_27",
    "vstar_43",
    "vstar_109",
    "vstar_59",
    "vstar_77",
    "vstar_53",
    "vstar_61",
]

POOL_B_RP_IDS = [
    "vstar_184",
    "vstar_121",
    "vstar_133",
    "vstar_118",
    "vstar_115",
    "vstar_116",
    "vstar_120",
    "vstar_124",
]

POOL_C_ABSENT_IDS = [
    "vstar_stress_absent_000",
    "vstar_stress_absent_001",
    "vstar_stress_absent_002",
    "vstar_stress_absent_003",
    "vstar_stress_absent_004",
    "vstar_stress_absent_005",
    "vstar_stress_absent_006",
    "vstar_stress_absent_007",
]

QWEN_NATIVE_MAX_PIXELS = 16384 * 28 * 28


def load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_free_vram_gb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out.splitlines()[0].strip()) / 1024.0


def assert_vram_headroom(stage_name: str, min_free_gb: float = 22.0) -> None:
    free_gb = get_free_vram_gb()
    print(f"[vram] Before {stage_name}: {free_gb:.2f} GiB free (min required: {min_free_gb:.1f} GiB)")
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient free GPU VRAM for {stage_name}: {free_gb:.2f} GiB < {min_free_gb:.1f} GiB. "
            "Aborting safely to avoid OOMing teammate workloads."
        )


def release_cuda(*objs: Any) -> None:
    for obj in objs:
        del obj
    release_cuda_memory()


def select_candidates(manifest: dict[str, Any], data_root: Path) -> dict[str, list[dict[str, Any]]]:
    vstar_by_id = {x["inference"]["id"]: x for x in manifest["benchmarks"]["vstar_bench"]}
    absent_by_id = {x["inference"]["id"]: x for x in manifest["benchmarks"]["vstar_absent_stress"]}

    pools: dict[str, list[dict[str, Any]]] = {"pool_a_da": [], "pool_b_rp": [], "pool_c_absent": []}

    for sid in POOL_A_DA_IDS:
        if sid in vstar_by_id:
            pools["pool_a_da"].append(vstar_by_id[sid])

    for sid in POOL_B_RP_IDS:
        if sid in vstar_by_id and len(vstar_by_id[sid]["gt_audit_only"].get("bboxes_xywh", [])) == 2:
            pools["pool_b_rp"].append(vstar_by_id[sid])
    # Top up Pool B to 8 dual-bbox RP items if any ID was missing
    if len(pools["pool_b_rp"]) < 8:
        seen = {x["inference"]["id"] for x in pools["pool_b_rp"]}
        for x in manifest["benchmarks"]["vstar_bench"]:
            if len(pools["pool_b_rp"]) >= 8:
                break
            if (
                x["inference"]["id"] not in seen
                and x["inference"].get("category") == "relative_position"
                and len(x["gt_audit_only"].get("bboxes_xywh", [])) == 2
            ):
                pools["pool_b_rp"].append(x)

    for sid in POOL_C_ABSENT_IDS:
        if sid in absent_by_id:
            pools["pool_c_absent"].append(absent_by_id[sid])

    # Attach resolved image sizes
    for items in pools.values():
        for item in items:
            img_path = data_root / item["inference"]["image_path"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing dataset image: {img_path}")
    return pools


def make_clean_payload(item: dict[str, Any], data_root: Path) -> dict[str, Any]:
    inf = dict(item["inference"])
    inf["image_path"] = str((data_root / inf["image_path"]).resolve())
    return inf


def run_stage1_qwen(
    pools: dict[str, list[dict[str, Any]]],
    data_root: Path,
    vz_mod: Any,
    pc_mod: Any,
    results: dict[str, Any],
) -> None:
    assert_vram_headroom("Stage 1 (Qwen2.5-VL-7B: Passive + U2 Retok + ViCrop + ZoomEye)")
    vz_mod.set_seed(42)
    adapter = vz_mod.VLMBackboneAdapter("qwen2_5_vl_7b", device="cuda:0")

    all_items = [(p_name, item) for p_name, items in pools.items() for item in items]
    for p_name, item in all_items:
        sid = item["inference"]["id"]
        payload = make_clean_payload(item, data_root)
        gt = item["gt_audit_only"]
        img = Image.open(payload["image_path"]).convert("RGB")
        prompt, option_tokens, _mode = vz_mod.format_question_and_choices(payload)
        gt_idx = vz_mod.parse_gt_option_index(gt, option_tokens, payload.get("options"))
        gt_label = option_tokens[gt_idx]

        entry = results["samples"][sid]
        entry["image_size"] = [img.width, img.height]
        entry["gt_label"] = gt_label
        entry["option_tokens"] = option_tokens

        # 1a) Native Passive Qwen2.5-VL-7B
        nat = adapter.score_options([img], prompt, option_tokens, max_pixels=QWEN_NATIVE_MAX_PIXELS)
        nat_lbl = option_tokens[int(nat["pred_idx"])]
        entry["models"]["passive_qwen"] = {
            "pred": nat_lbl,
            "correct": nat_lbl == gt_label,
            "confidence": round(float(nat["confidence"]), 4),
            "visual_tokens": int(nat["num_visual_tokens"]),
        }

        # 1b) U2 Re-Tokenization 3-way control on Pool A
        if p_name == "pool_a_da":
            low_img = pc_mod.resize_max_side(img, 448)
            nat_crops, up_crops = pc_mod.build_matched_gt_crops(
                img,
                low_img,
                gt["bboxes_xywh"],
            )
            r_low = adapter.score_options([low_img], prompt, option_tokens, max_pixels=QWEN_NATIVE_MAX_PIXELS)
            r_retok = adapter.score_options(
                [low_img, *up_crops], prompt, option_tokens, max_pixels=QWEN_NATIVE_MAX_PIXELS
            )
            r_natc = adapter.score_options(
                [low_img, *nat_crops], prompt, option_tokens, max_pixels=QWEN_NATIVE_MAX_PIXELS
            )
            entry["models"]["u2_retok_qwen"] = {
                "full_448": {
                    "pred": option_tokens[int(r_low["pred_idx"])],
                    "correct": option_tokens[int(r_low["pred_idx"])] == gt_label,
                    "confidence": round(float(r_low["confidence"]), 4),
                    "visual_tokens": int(r_low["num_visual_tokens"]),
                },
                "retokenize_448_0newpx": {
                    "pred": option_tokens[int(r_retok["pred_idx"])],
                    "correct": option_tokens[int(r_retok["pred_idx"])] == gt_label,
                    "confidence": round(float(r_retok["confidence"]), 4),
                    "visual_tokens": int(r_retok["num_visual_tokens"]),
                },
                "native_gt_crop": {
                    "pred": option_tokens[int(r_natc["pred_idx"])],
                    "correct": option_tokens[int(r_natc["pred_idx"])] == gt_label,
                    "confidence": round(float(r_natc["confidence"]), 4),
                    "visual_tokens": int(r_natc["num_visual_tokens"]),
                },
            }

        # 1c) ViCrop (rel_att)
        vc = vz_mod.run_vicrop_inference(adapter, payload, override_image=img, eval_t1=True)
        vc_lbl = option_tokens[int(vc["final"]["pred_idx"])]
        entry["models"]["vicrop_qwen"] = {
            "pred": vc_lbl,
            "correct": vc_lbl == gt_label,
            "confidence": round(float(vc["final"]["confidence"]), 4),
            "bboxes_xyxy": vc["selected_bboxes_xyxy"],
            "passes": int(vc["total_forward_passes"]),
        }

        # 1d) ZoomEye (tree search) on Pool B & Pool C (and Pool A for gallery completeness)
        ze = vz_mod.run_zoomeye_inference(
            adapter,
            payload,
            vz_mod.DEFAULT_ZOOMEYE_IC_EXAMPLES,
            override_image=img,
            eval_fixed_t_depths=False,
        )
        ze_lbl = option_tokens[int(ze["final"]["pred_idx"])]
        entry["models"]["zoomeye_qwen"] = {
            "pred": ze_lbl,
            "correct": ze_lbl == gt_label,
            "confidence": round(float(ze["final"]["confidence"]), 4),
            "bboxes_xyxy": ze["selected_bboxes_xyxy"],
            "used_zoom": bool(ze["used_zoom"]),
            "passes": int(ze["total_forward_passes"]),
            "num_pops": int(ze["num_pops"]),
            "targets_extracted": ze["targets_extracted"],
        }
        print(
            f"  [stage1] {sid:24s} gt={gt_label} | passive={nat_lbl} | "
            f"vicrop={vc_lbl} box={vc['selected_bboxes_xyxy'][0]} | "
            f"zoomeye={ze_lbl} passes={ze['total_forward_passes']}"
        )

    release_cuda(adapter)


def run_stage2_zwz(
    pools: dict[str, list[dict[str, Any]]],
    data_root: Path,
    zw_mod: Any,
    results: dict[str, Any],
) -> None:
    assert_vram_headroom("Stage 2 (ZwZ-7B: Single-pass no-CoT + U5 Counterfactual Masking)")
    zw_mod.set_seed(42)
    evaluator = zw_mod.ZwZEvaluator("inclusionAI/ZwZ-7B", device="cuda:0")
    rng = random.Random(42)

    all_items = [(p_name, item) for p_name, items in pools.items() for item in items]
    for p_name, item in all_items:
        sid = item["inference"]["id"]
        payload = make_clean_payload(item, data_root)
        gt = item["gt_audit_only"]
        is_yesno = p_name == "pool_c_absent"
        img = Image.open(payload["image_path"]).convert("RGB")
        gt_norm = zw_mod.normalize_gt_answer(gt["answer"], is_yesno=is_yesno, options=payload.get("options"))

        rec = evaluator.score_nocot_single(payload, [img], is_yesno=is_yesno, image_mode="single")
        entry = results["samples"][sid]
        entry["models"]["zwz_nocot"] = {
            "pred": rec["pred"],
            "correct": rec["pred"] == gt_norm,
            "confidence": round(float(rec["confidence"]), 4),
            "visual_tokens": int(rec["visual_tokens"]),
        }

        # U5 Counterfactual masking on Pool A
        if p_name == "pool_a_da":
            gt_xyxy = [(b[0], b[1], b[0] + b[2], b[1] + b[3]) for b in gt["bboxes_xywh"]]
            masked_gt_img, gt_area_frac = zw_mod.mask_boxes_on_image(img, gt_xyxy)
            rand_boxes = zw_mod.sample_equal_area_random_boxes(img.width, img.height, gt_xyxy, rng)
            masked_rand_img, _ = zw_mod.mask_boxes_on_image(img, rand_boxes)

            rec_gt = evaluator.score_nocot_single(payload, [masked_gt_img], is_yesno=False, image_mode="single")
            rec_rand = evaluator.score_nocot_single(payload, [masked_rand_img], is_yesno=False, image_mode="single")
            entry["models"]["u5_counterfactual_zwz"] = {
                "gt_masked_area_pct": round(gt_area_frac * 100.0, 4),
                "random_boxes_xyxy": [[round(v, 1) for v in rb] for rb in rand_boxes],
                "clean": {"pred": rec["pred"], "correct": rec["pred"] == gt_norm},
                "gt_masked": {"pred": rec_gt["pred"], "correct": rec_gt["pred"] == gt_norm},
                "random_masked": {"pred": rec_rand["pred"], "correct": rec_rand["pred"] == gt_norm},
            }
            print(
                f"  [stage2-u5] {sid:20s} area={gt_area_frac * 100:.3f}% | "
                f"clean={rec['pred']}({rec['pred'] == gt_norm}) "
                f"rand={rec_rand['pred']}({rec_rand['pred'] == gt_norm}) "
                f"gt_mask={rec_gt['pred']}({rec_gt['pred'] == gt_norm})"
            )
        else:
            print(f"  [stage2] {sid:24s} gt={gt_norm} | zwz={rec['pred']}")

    release_cuda(evaluator)


def run_stage3_deepeyes(
    pools: dict[str, list[dict[str, Any]]],
    data_root: Path,
    de_mod: Any,
    results: dict[str, Any],
    cleanup_cache: bool = True,
) -> None:
    assert_vram_headroom("Stage 3 (DeepEyes-7B: RL Multi-Turn Zoom)")
    de_mod.set_seed(42)
    engine = de_mod.DeepEyesEngine(de_mod.MODEL_ID, device="cuda:0")

    all_items = [(p_name, item) for p_name, items in pools.items() for item in items]
    for p_name, item in all_items:
        sid = item["inference"]["id"]
        payload = make_clean_payload(item, data_root)
        gt = item["gt_audit_only"]
        img = Image.open(payload["image_path"]).convert("RGB")
        de_prompt, direct_prompt, option_tokens, task_mode, option_text_map = de_mod.format_deepeyes_and_direct_prompts(
            payload
        )
        gt_idx = de_mod.parse_gt_option_index(gt, option_tokens, payload.get("options"))
        gt_label = option_tokens[gt_idx]

        roll = engine.run_agentic_rollout(
            ori_image=img,
            deepeyes_prompt=de_prompt,
            direct_prompt=direct_prompt,
            option_tokens=option_tokens,
            task_mode=task_mode,
            option_text_map=option_text_map,
            max_turns=6,
            max_new_tokens=512,
            compute_final_logits=False,
            compute_t1_cap_if_multi=False,
        )
        pred_lbl = option_tokens[int(roll["pred_idx"])]
        bboxes = roll.get("zoomed_bboxes_orig", [])

        de_entry: dict[str, Any] = {
            "pred": pred_lbl,
            "correct": pred_lbl == gt_label,
            "zoom_turns": int(roll.get("zoom_turns", len(bboxes))),
            "bboxes_xyxy": bboxes,
            "raw_answer": str(roll.get("ans_raw", ""))[:120],
        }

        # On Pool B (RP), also record crop_only prediction to show over-zoom context loss
        if p_name == "pool_b_rp" and bboxes:
            crops = [de_mod.crop_native_resized(img, b) for b in bboxes]
            co_res = engine.score_option_logits(
                images=crops,
                prompt_text=direct_prompt,
                option_tokens=option_tokens,
            )
            co_lbl = option_tokens[int(co_res["pred_idx"])]
            de_entry["crop_only_pred"] = co_lbl
            de_entry["crop_only_correct"] = co_lbl == gt_label

        results["samples"][sid]["models"]["deepeyes_7b"] = de_entry
        print(f"  [stage3] {sid:24s} gt={gt_label} | deepeyes={pred_lbl} turns={de_entry['zoom_turns']} boxes={bboxes}")

    release_cuda(engine)

    if cleanup_cache:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        de_cache = hf_home / "hub" / "models--ChenShawn--DeepEyes-7B"
        if de_cache.exists():
            shutil.rmtree(de_cache)
            print(f"[cleanup] Removed temporary DeepEyes cache: {de_cache}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture authentic qualitative cases for Phase 1 static figures.")
    parser.add_argument(
        "--manifest",
        default="results/manifests/vlm_phase1_frozen.json",
        help="Path to frozen Phase 1 zero-leakage VLM benchmark manifest JSON.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("AVBENCH_DATA_ROOT", "./data"),
        help="Dataset root directory containing vstar_bench/ and HR-Bench images.",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root containing benchmarks/phase1/ evaluation scripts.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/qualitative_cases.json",
        help="Output JSON path for qualitative replay results.",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Run a single stage (resuming from existing output JSON) or all stages.",
    )
    parser.add_argument(
        "--skip-deepeyes",
        action="store_true",
        help="Skip Stage 3 (DeepEyes-7B) if offline or disk-constrained.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    data_root = Path(args.data_root).resolve()
    repo_root = Path(args.repo_root).resolve()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, encoding="utf-8") as fh:
        manifest = json.load(fh)

    pools = select_candidates(manifest, data_root)
    print(
        f"[init] Loaded candidate pools: A={len(pools['pool_a_da'])}, "
        f"B={len(pools['pool_b_rp'])}, C={len(pools['pool_c_absent'])}"
    )

    if out_path.is_file() and args.stage in {"2", "3"}:
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[resume] Loaded existing qualitative JSON from {out_path}")
    else:
        results = {
            "meta": {
                "purpose": "TIER1_FUNCTIONAL_ONLY qualitative case-study replay for Phase 1 static figures",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "u1_timing_certified": False,
                "note": "All quantitative U1-U6 metrics in figures come strictly from verified results/**/*.json.",
            },
            "pools": {k: [x["inference"]["id"] for x in v] for k, v in pools.items()},
            "samples": {},
        }
        for p_name, items in pools.items():
            for item in items:
                sid = item["inference"]["id"]
                results["samples"][sid] = {
                    "pool": p_name,
                    "id": sid,
                    "image_path": item["inference"]["image_path"],
                    "question": item["inference"]["question"],
                    "options": item["inference"].get("options"),
                    "category": item["inference"].get("category"),
                    "gt_bboxes_xywh": item["gt_audit_only"].get("bboxes_xywh", []),
                    "gt_target_objects": item["gt_audit_only"].get("target_objects", []),
                    "gt_queried_object": item["gt_audit_only"].get("queried_object"),
                    "gt_answer_raw": item["gt_audit_only"].get("answer"),
                    "models": {},
                }

    if args.stage in {"1", "all"}:
        pc_mod = load_module_from_path(
            "phase1_passive_controls",
            repo_root / "benchmarks/phase1/vlm_training_free/eval_passive_vlm_controls.py",
        )
        vz_mod = load_module_from_path(
            "phase1_vicrop_zoomeye",
            repo_root / "benchmarks/phase1/vlm_training_free/eval_vicrop_zoomeye.py",
        )
        run_stage1_qwen(pools, data_root, vz_mod, pc_mod, results)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.stage in {"2", "all"}:
        zw_mod = load_module_from_path(
            "phase1_zwz",
            repo_root / "benchmarks/phase1/vlm_trained/eval_zwz_7b.py",
        )
        run_stage2_zwz(pools, data_root, zw_mod, results)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.stage in {"3", "all"} and not args.skip_deepeyes:
        try:
            de_mod = load_module_from_path(
                "phase1_deepeyes",
                repo_root / "benchmarks/phase1/vlm_trained/eval_deepeyes_7b.py",
            )
            run_stage3_deepeyes(pools, data_root, de_mod, results, cleanup_cache=True)
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[warn] Stage 3 (DeepEyes-7B) failed and was skipped gracefully: {exc}", file=sys.stderr)
            results["meta"]["deepeyes_error"] = str(exc)
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[done] Saved qualitative replay ({len(results['samples'])} samples) to {out_path} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
