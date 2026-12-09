#!/usr/bin/env python3
"""Phase 1 Parity Verification Runner (DeepEyes-7B, V*/SEAL, aViT).

Executes:
  - `check_quiescence`: NVML quiescence verification.
  - `parity_deepeyes`: DeepEyes-7B true 448px re-localization U2, fixed delimiter-bounded `"A "`
    MCQ regex, and no-CoT direct-logit calibration on `vlm_balanced_canonical.json`.
  - `parity_seal`: V*/SEAL paired Fixed-T=0 with vs without `expand2square` on V*191 & HR4K 200
    (run in isolated SEAL environment with `transformers==4.34.1`).
  - `parity_avit`: aViT aligned `CanViTParityProbe` (`LN + Drop + BN2d + 1x1 Conv`,
    `ScaleJitter[0.5, 2.0]`, `lr=0.003`, `wd=1e-4`, `T=1,4,8,16` supervision) on ADE20K.
  - `merge`: Assembles and invariant-verifies `results/phase2/phase1_parity_verification.json`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from avbench.core.invariants import (
    SupervisionTag,
    U1Certification,
    assert_complete_benchmark_report,
    assert_no_forbidden_metadata,
    assert_no_null_or_nonfinite,
)
from avbench.core.metrics import (
    compute_auroc,
    compute_ece,
    compute_mcnemar_summary,
    compute_unified_u2_net_gain_ratio,
)
from avbench.core.profiling import (
    EXIT_CODE_CONTENTION_YIELD,
    GPUContentionError,
    check_gpu_quiescence,
    release_cuda_memory,
    yield_if_gpu_contended,
)
from avbench.datasets.manifest import resolve_data_root
from benchmarks.phase2.eval_causal_closure import ClosureVLMEngine, _crop_pil_xyxy_norm
from benchmarks.phase2.eval_causal_disentanglement import (
    _append_jsonl_ckpt,
    _atomic_write_json,
    _format_standard_prompt,
    _get_mcq_option_items,
    _load_jsonl_ckpt,
    _normalize_gt,
    _purge_hf_model_cache,
    _resize_max_side,
)

V3_QWEN_MIN_PIXELS = 4 * 28 * 28  # 3,136
V3_QWEN_NATIVE_MAX_PIXELS = 16384 * 28 * 28  # 12,845,056
DEEPEYES_ID = "ChenShawn/DeepEyes-7B"


def _smoke_stratified_slice(items: Sequence[Mapping[str, Any]], key_fn: Any, per_group: int) -> list[dict[str, Any]]:
    buckets: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in items:
        k = key_fn(item)
        if len(buckets[k]) < per_group:
            buckets[k].append(dict(item))
    out: list[dict[str, Any]] = []
    for k in sorted(buckets.keys(), key=str):
        out.extend(buckets[k])
    return out


# ---------------------------------------------------------------------------
# Wave R2-A: DeepEyes-7B Parity (true 448px re-loc U2, fixed "A " regex, no-CoT cal)
# ---------------------------------------------------------------------------
def _extract_deepeyes_mcq_fixed(response_text: str, valid_letters: Sequence[str]) -> str | None:
    """Fixed delimiter-bounded MCQ parser (NEVER matches English article 'A ' in 'A red car...')."""
    m_tag = re.search(r"<answer>(.*?)</answer>", response_text, flags=re.DOTALL | re.IGNORECASE)
    raw = m_tag.group(1).strip() if m_tag else response_text.strip()
    valid = set(valid_letters)
    # 1. Exact standalone letter: "A", "(A)", "A."
    m1 = re.match(r"^\(?([A-D])\)?\.?$", raw.upper())
    if m1 and m1.group(1) in valid:
        return m1.group(1)
    # 2. Explicit option delimiter: "A.", "A)", "(A)", "A:", "Option A", "Answer: A"
    m2 = re.match(r"^(?:option\s+|answer\s*[:\-]?\s*)?\(?([A-D])\)?[\.\):](?:\s|$)", raw, flags=re.IGNORECASE)
    if m2 and m2.group(1).upper() in valid:
        return m2.group(1).upper()
    m3 = re.search(r"\b(?:option|answer)\s*(?:is\s*)?\(?([A-D])\)?\b", raw, flags=re.IGNORECASE)
    if m3 and m3.group(1).upper() in valid:
        return m3.group(1).upper()
    return None


def _run_parity_deepeyes_wave(
    *,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    """R2-A: DeepEyes-7B true 448px re-localization U2 + fixed regex + no-CoT calibration."""
    import torch

    yield_if_gpu_contended(check_util=False, require_nvml=True)
    if smoke:
        vstar_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_bench"], lambda x: x["gt_audit_only"]["rp_sub_type"], per_group=4
        )
        hr4k_items = _smoke_stratified_slice(
            manifest["benchmarks"]["hrbench_4k_v2"], lambda x: x["gt_audit_only"]["is_ocr_question_only"], per_group=6
        )
        pope_items = _smoke_stratified_slice(
            manifest["benchmarks"]["pope_v2"], lambda x: x["gt_audit_only"]["answer"], per_group=6
        )
        absent_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_absent_stress_v2"], lambda x: x["gt_audit_only"]["true_presence"], per_group=6
        )
    else:
        vstar_items = list(manifest["benchmarks"]["vstar_bench"])
        hr4k_items = list(manifest["benchmarks"]["hrbench_4k_v2"])
        pope_items = list(manifest["benchmarks"]["pope_v2"])
        absent_items = list(manifest["benchmarks"]["vstar_absent_stress_v2"])

    engine = ClosureVLMEngine(model_id=DEEPEYES_ID)
    try:
        # 1. True 448px re-localization U2 on V*Bench 191 using official DeepEyes SYSTEM_PROMPT_V2 + USER_PROMPT_V2
        de_dir = Path(__file__).resolve().parent.parent / "phase1" / "vlm_trained"
        if str(de_dir) not in sys.path:
            sys.path.insert(0, str(de_dir))
        import deepeyes_7b_audit as de_mod  # type: ignore[import-not-found]

        u2_ckpt = ckpt_dir / "parity_deepeyes_u2_448.ckpt.jsonl"
        u2_cache = _load_jsonl_ckpt(u2_ckpt)
        for item in vstar_items:
            vid = str(item["inference"]["id"])
            if vid in u2_cache:
                continue
            yield_if_gpu_contended(check_util=False, require_nvml=True)
            inf, gt = item["inference"], item["gt_audit_only"]
            assert_no_forbidden_metadata(inf)
            labels = [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
            gt_ans = _normalize_gt(gt["answer"], False, inf.get("options"))
            dir_prompt = _format_standard_prompt(inf, False)

            with Image.open(data_root / inf["image_path"]) as im:
                ori = im.convert("RGB")
                low448 = _resize_max_side(ori, 448)
                lw, lh = low448.size

                r_448 = engine.score_forward(dir_prompt, [low448], labels, False)

                # Generate 448px-native tool call with official DeepEyes SYSTEM_PROMPT_V2 + USER_PROMPT_V2
                messages = [
                    {"role": "system", "content": de_mod.SYSTEM_PROMPT_V2},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": dir_prompt + de_mod.USER_PROMPT_V2},
                        ],
                    },
                ]
                chat_txt = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                gen_inputs = engine.processor(text=[chat_txt], images=[low448], return_tensors="pt", padding=False)
                gen_inputs = {k: v.to(engine.device) if torch.is_tensor(v) else v for k, v in gen_inputs.items()}
                with torch.inference_mode():
                    gen_ids = engine.model.generate(**gen_inputs, max_new_tokens=256, do_sample=False)
                gen_txt = engine.tokenizer.decode(
                    gen_ids[0][gen_inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )

                # Parse bbox_2d in 448px coordinates -> normalize [0, 1]
                boxes_norm: list[list[float]] = []
                for m_box in re.finditer(
                    r"\"bbox_2d\"\s*:\s*\[\s*([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\s*,\s*([\d\.]+)\s*\]", gen_txt
                ):
                    x1, y1, x2, y2 = [float(m_box.group(i)) for i in range(1, 5)]
                    if max(x1, y1, x2, y2) > 1.5:
                        x1, y1, x2, y2 = x1 / float(lw), y1 / float(lh), x2 / float(lw), y2 / float(lh)
                    x1, y1, x2, y2 = (
                        max(0.0, min(1.0, x1)),
                        max(0.0, min(1.0, y1)),
                        max(0.0, min(1.0, x2)),
                        max(0.0, min(1.0, y2)),
                    )
                    if x2 > x1 + 1e-3 and y2 > y1 + 1e-3:
                        boxes_norm.append([x1, y1, x2, y2])

                if boxes_norm:
                    up_crops = [
                        _crop_pil_xyxy_norm(low448, b, pad_frac=0.0).resize((448, 448), Image.BICUBIC)
                        for b in boxes_norm[:2]
                    ]
                    nat_crops = [_crop_pil_xyxy_norm(ori, b, pad_frac=0.0) for b in boxes_norm[:2]]
                    r_up = engine.score_forward(dir_prompt, [low448] + up_crops, labels, False)
                    r_nat = engine.score_forward(dir_prompt, [low448] + nat_crops, labels, False)
                    c_up = int(r_up["pred"] == gt_ans)
                    c_nat = int(r_nat["pred"] == gt_ans)
                else:
                    c_up = int(r_448["pred"] == gt_ans)
                    c_nat = int(r_448["pred"] == gt_ans)

                cot_pred = _extract_deepeyes_mcq_fixed(gen_txt, labels)

            rec = {
                "key": vid,
                "zoomed_at_448": int(len(boxes_norm) > 0),
                "c_448_only": int(r_448["pred"] == gt_ans),
                "c_448_upsampled": c_up,
                "c_448_native_crop": c_nat,
                "cot_fixed_regex_correct": int(cot_pred == gt_ans) if cot_pred is not None else 0,
                "cot_parsed": int(cot_pred is not None),
            }
            _append_jsonl_ckpt(u2_ckpt, rec)
            u2_cache[vid] = rec

        # 2. no-CoT direct-logit calibration on HR4K v2, POPE v2, V* Absent Stress v2
        cal_ckpt = ckpt_dir / "parity_deepeyes_nocot_cal.ckpt.jsonl"
        cal_cache = _load_jsonl_ckpt(cal_ckpt)
        for bname, items_list, is_yn in (
            ("hrbench_4k_v2", hr4k_items, False),
            ("pope_v2", pope_items, True),
            ("vstar_absent_stress_v2", absent_items, True),
        ):
            for item in items_list:
                iid = str(item["inference"]["id"])
                k = f"{bname}_{iid}"
                if k in cal_cache:
                    continue
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                inf, gt = item["inference"], item["gt_audit_only"]
                assert_no_forbidden_metadata(inf)
                labels = ["Yes", "No"] if is_yn else [lbl for lbl, _ in _get_mcq_option_items(inf.get("options", {}))]
                gt_ans = _normalize_gt(gt["answer"], is_yn, inf.get("options"))
                with Image.open(data_root / inf["image_path"]) as im:
                    r = engine.score_forward(_format_standard_prompt(inf, is_yn), [im.convert("RGB")], labels, is_yn)
                probs = r["probs"]
                conf = float(max(probs.values()))
                rec = {
                    "key": k,
                    "bench": bname,
                    "correct": int(r["pred"] == gt_ans),
                    "conf": round(conf, 6),
                    "is_present": int(gt_ans == "Yes") if is_yn else 1,
                    "pred_yes": int(r["pred"] == "Yes") if is_yn else 0,
                    "p_yes": round(float(probs.get("Yes", 0.0)), 6) if is_yn else 0.0,
                }
                _append_jsonl_ckpt(cal_ckpt, rec)
                cal_cache[k] = rec

        u2_recs = [u2_cache[str(x["inference"]["id"])] for x in vstar_items]
        acc_448 = round(100.0 * float(np.mean([r["c_448_only"] for r in u2_recs])), 2)
        acc_up = round(100.0 * float(np.mean([r["c_448_upsampled"] for r in u2_recs])), 2)
        acc_nat = round(100.0 * float(np.mean([r["c_448_native_crop"] for r in u2_recs])), 2)

        cal_out: dict[str, Any] = {}
        for bname, items_list, is_yn in (
            ("hrbench_4k_v2", hr4k_items, False),
            ("pope_v2", pope_items, True),
            ("vstar_absent_stress_v2", absent_items, True),
        ):
            recs = [cal_cache[f"{bname}_{x['inference']['id']}"] for x in items_list]
            confs = np.asarray([r["conf"] for r in recs], dtype=np.float64)
            corrs = np.asarray([r["correct"] for r in recs], dtype=np.float64)
            entry: dict[str, Any] = {
                "n": len(recs),
                "acc_pct": round(100.0 * float(np.mean(corrs)), 2),
                "ece_10bin": round(float(compute_ece(confs, corrs, n_bins=10)), 6),
            }
            if is_yn:
                abs_r = [r for r in recs if r["is_present"] == 0]
                entry["absent_fp_pct"] = (
                    round(100.0 * float(np.mean([r["pred_yes"] for r in abs_r])), 2) if abs_r else 0.0
                )
                entry["auroc"] = round(
                    float(
                        compute_auroc(
                            np.asarray([r["p_yes"] for r in recs]), np.asarray([r["is_present"] for r in recs])
                        )
                    ),
                    6,
                )
            cal_out[bname] = entry

        out = {
            "model_id": DEEPEYES_ID,
            "u2_true_448px_relocalization_vstar": {
                "n": len(u2_recs),
                "zoom_trigger_rate_at_448_pct": round(100.0 * float(np.mean([r["zoomed_at_448"] for r in u2_recs])), 2),
                "acc_448_only_pct": acc_448,
                "acc_448_upsampled_0newpx_pct": acc_up,
                "acc_448_native_crop_pct": acc_nat,
                "unified_u2_net_gain": compute_unified_u2_net_gain_ratio(acc_up, acc_448, acc_nat),
                "cot_fixed_regex_parse_rate_pct": round(100.0 * float(np.mean([r["cot_parsed"] for r in u2_recs])), 2),
            },
            "nocot_direct_logit_calibration_manifest_v2": cal_out,
        }
        _atomic_write_json(ckpt_dir / "wave_parity_deepeyes.json", out)
        return out
    finally:
        engine.close()
        if purge_hf_cache:
            _purge_hf_model_cache(DEEPEYES_ID)


# ---------------------------------------------------------------------------
# Wave R2-B: V*/SEAL T=0 expand2square Parity (runs in .venv_seal!)
# ---------------------------------------------------------------------------
def _run_parity_seal_wave(
    *,
    manifest: Mapping[str, Any],
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
    purge_hf_cache: bool,
) -> dict[str, Any]:
    """R2-B: Paired Fixed-T=0 WITH vs WITHOUT `expand2square` on V*Bench 191 & HR4K v2 200."""
    yield_if_gpu_contended(check_util=False, require_nvml=True)

    # Import official SEAL helpers from Phase 1 audit script
    seal_dir = Path(__file__).resolve().parent.parent / "phase1" / "vlm_trained"
    if str(seal_dir) not in sys.path:
        sys.path.insert(0, str(seal_dir))
    import eval_vstar_seal as seal_mod  # type: ignore[import-not-found]

    if smoke:
        vstar_items = _smoke_stratified_slice(
            manifest["benchmarks"]["vstar_bench"], lambda x: x["gt_audit_only"]["rp_sub_type"], per_group=4
        )
        hr4k_items = _smoke_stratified_slice(
            manifest["benchmarks"]["hrbench_4k_v2"], lambda x: x["gt_audit_only"]["is_ocr_question_only"], per_group=6
        )
    else:
        vstar_items = list(manifest["benchmarks"]["vstar_bench"])
        hr4k_items = list(manifest["benchmarks"]["hrbench_4k_v2"])

    # Load VQA_LLM ONLY (`craigwu/seal_vqa_7b`) — Fixed-T=0 never invokes VSM search!
    vstar_repo = Path(os.environ.get("AVBENCH_THIRD_PARTY_ROOT", "./third_party")) / "vstar"
    if str(vstar_repo) not in sys.path:
        sys.path.insert(0, str(vstar_repo))
    from LLaVA.llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX  # type: ignore[import-not-found]
    from LLaVA.llava.conversation import SeparatorStyle, conv_templates  # type: ignore[import-not-found]
    from LLaVA.llava.mm_utils import (  # type: ignore[import-not-found]
        get_model_name_from_path,
        tokenizer_image_object_token,
    )
    from LLaVA.llava.model.builder import load_pretrained_model  # type: ignore[import-not-found]
    from LLaVA.llava.utils import disable_torch_init  # type: ignore[import-not-found]

    disable_torch_init()
    vqa_path = "craigwu/seal_vqa_7b"
    runner = object.__new__(seal_mod.SEALForensicEngine)
    runner.DEFAULT_IMAGE_TOKEN = DEFAULT_IMAGE_TOKEN
    runner.IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
    runner.SeparatorStyle = SeparatorStyle
    runner.conv_templates = conv_templates
    runner.tokenizer_image_object_token = tokenizer_image_object_token
    model_name = get_model_name_from_path(vqa_path) + "llava"
    runner.vqa_tokenizer, runner.vqa_model, runner.vqa_image_processor, runner.vqa_context_len = load_pretrained_model(
        vqa_path, None, model_name, device_map="auto"
    )
    runner.vqa_model.eval()
    runner.vqa_conv_type = str(seal_mod.FROZEN_HYPERPARAMS["vqa_conv_type"])
    runner.image_mean_rgb = tuple(int(x * 255) for x in runner.vqa_image_processor.image_mean)

    ckpt = ckpt_dir / "parity_seal_t0.ckpt.jsonl"
    cache = _load_jsonl_ckpt(ckpt)
    try:
        results_by_bench: dict[str, Any] = {}
        for bname, items_list in (("vstar_bench", vstar_items), ("hrbench_4k_v2", hr4k_items)):
            raw_c: list[bool] = []
            sq_c: list[bool] = []
            for item in items_list:
                iid = str(item["inference"]["id"])
                k = f"{bname}_{iid}"
                if k not in cache:
                    yield_if_gpu_contended(check_util=False, require_nvml=True)
                    inf, gt = item["inference"], item["gt_audit_only"]
                    assert_no_forbidden_metadata(inf)
                    opt_keys, opt_strs, _ = seal_mod.extract_seal_options(inf)
                    gt_ans = _normalize_gt(gt["answer"], False, inf.get("options"))
                    gt_idx = opt_keys.index(gt_ans) if gt_ans in opt_keys else 0
                    with Image.open(data_root / inf["image_path"]) as im:
                        raw_img = im.convert("RGB")
                        sq_img, _, _ = seal_mod.expand2square(raw_img, runner.image_mean_rgb)
                        r_raw = runner.multiple_choices_score(raw_img, str(inf["question"]), opt_strs)
                        r_sq = runner.multiple_choices_score(sq_img, str(inf["question"]), opt_strs)
                    rec = {
                        "key": k,
                        "raw_correct": int(r_raw["pred_idx"] == gt_idx),
                        "sq_correct": int(r_sq["pred_idx"] == gt_idx),
                    }
                    _append_jsonl_ckpt(ckpt, rec)
                    cache[k] = rec
                raw_c.append(bool(cache[k]["raw_correct"]))
                sq_c.append(bool(cache[k]["sq_correct"]))

            results_by_bench[bname] = {
                "n": len(raw_c),
                "t0_raw_img_acc_pct": round(100.0 * float(np.mean(raw_c)), 2),
                "t0_expand2square_acc_pct": round(100.0 * float(np.mean(sq_c)), 2),
                "mcnemar_expand2square_vs_raw": compute_mcnemar_summary(sq_c, raw_c),
            }
        out = {"model_id": "craigwu/seal_vqa_7b", "t0_expand2square_parity": results_by_bench}
        _atomic_write_json(ckpt_dir / "wave_parity_seal.json", out)
        return out
    finally:
        del runner
        release_cuda_memory()
        if purge_hf_cache:
            _purge_hf_model_cache("craigwu/seal_vqa_7b")
            _purge_hf_model_cache("craigwu/seal_vsm_7b")


# ---------------------------------------------------------------------------
# Wave R2-C: aViT Aligned CanViTParityProbe on ADE20K
# ---------------------------------------------------------------------------
def _run_parity_avit_wave(
    *,
    data_root: Path,
    ckpt_dir: Path,
    smoke: bool,
) -> dict[str, Any]:
    """R2-C: Train CanViTParityProbe (LN+Drop+BN2d+Conv1x1, ScaleJitter[0.5,2.0], T=1,4,8,16) on aViT."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import functional as TF

    yield_if_gpu_contended(check_util=False, require_nvml=True)

    avit_root = Path(os.environ.get("AVBENCH_THIRD_PARTY_ROOT", "./third_party")) / "aViT"
    if str(avit_root) not in sys.path:
        sys.path.insert(0, str(avit_root))
    avit_audit_dir = Path(__file__).resolve().parent.parent / "phase1" / "dedicated"
    if str(avit_audit_dir) not in sys.path:
        sys.path.insert(0, str(avit_audit_dir))

    import avit  # type: ignore[import-not-found]
    import eval_avit_ade20k as av_mod  # type: ignore[import-not-found]

    ade_root = data_root / "ade20k" / "ADEChallengeData2016"
    if not ade_root.is_dir():
        ade_root = data_root.parent / "ade20k" / "ADEChallengeData2016"

    ckpt_path = avit_root / "checkpoints" / "avit_dinov2_vitb14_reg_512.pt"
    device = "cuda:0"
    model = avit.load(str(ckpt_path), device=device)
    model.m.eval()
    for p in model.m.parameters():
        p.requires_grad_(False)

    scene_px = int(model.frame.scene)
    grid = int(model.frame.grid)
    embed_dim = int(model.backbone.width)

    class _AlignedProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(embed_dim)
            self.drop = nn.Dropout(0.1)
            self.bn = nn.BatchNorm2d(embed_dim)
            self.conv = nn.Conv2d(embed_dim, 150, kernel_size=1)

        def forward(self, feat_grid: Any) -> Any:
            x = self.drop(self.norm(feat_grid.float())).permute(0, 3, 1, 2).contiguous()
            return self.conv(self.bn(x))

    class _ScaleJitterADE20K(Dataset[tuple[Any, Any]]):
        def __init__(self, pairs: list[tuple[Path, Path]], train: bool) -> None:
            self.pairs = pairs
            self.train = train

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            img_p, ann_p = self.pairs[idx]
            img = Image.open(img_p).convert("RGB")
            ann = Image.open(ann_p)
            if self.train:
                sc = random.uniform(0.5, 2.0)
                ns = max(64, round(scene_px * sc))
                img = TF.resize(img, [ns, ns], interpolation=TF.InterpolationMode.BILINEAR)
                ann = TF.resize(ann, [ns, ns], interpolation=TF.InterpolationMode.NEAREST)
                if random.random() < 0.5:
                    img = TF.hflip(img)
                    ann = TF.hflip(ann)
                if ns >= scene_px:
                    top = random.randint(0, ns - scene_px)
                    left = random.randint(0, ns - scene_px)
                    img = TF.crop(img, top, left, scene_px, scene_px)
                    ann = TF.crop(ann, top, left, scene_px, scene_px)
                else:
                    pad_r, pad_b = scene_px - ns, scene_px - ns
                    img = TF.pad(img, [0, 0, pad_r, pad_b], fill=(124, 116, 104))
                    ann = TF.pad(ann, [0, 0, pad_r, pad_b], fill=0)
            else:
                img = TF.resize(img, [scene_px, scene_px], interpolation=TF.InterpolationMode.BILINEAR)
                ann = TF.resize(ann, [scene_px, scene_px], interpolation=TF.InterpolationMode.NEAREST)

            u8 = torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()
            lbl_raw = torch.from_numpy(np.array(ann, dtype=np.int64, copy=True))
            lbl = torch.where(lbl_raw == 0, torch.full_like(lbl_raw, 255), lbl_raw - 1)
            return u8, lbl

    def _collect_pairs(split: str) -> list[tuple[Path, Path]]:
        img_d = ade_root / "images" / split
        ann_d = ade_root / "annotations" / split
        return [
            (p, ann_d / f"{p.stem}.png") for p in sorted(img_d.glob("*.jpg")) if (ann_d / f"{p.stem}.png").is_file()
        ]

    train_pairs = _collect_pairs("training")[: (64 if smoke else None)]
    val_pairs = _collect_pairs("validation")[: (32 if smoke else None)]

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    probe = _AlignedProbe().to(device)
    epochs = 1 if smoke else 16
    batch_size = 32 if smoke else 64
    num_workers = 4 if smoke else 8
    probe_ckpt_path = ckpt_dir / f"avit_aligned_probe_ep{epochs}.pt"
    ds_tr = _ScaleJitterADE20K(train_pairs, train=True)
    loader_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    opt = torch.optim.AdamW(probe.parameters(), lr=0.003, weight_decay=1e-4)
    total_steps = max(1, epochs * len(loader_tr))
    warmup_steps = max(1, len(loader_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            float(s + 1) / float(warmup_steps)
            if s < warmup_steps
            else 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        ),
    )

    sup_steps = (0, 3, 7, 15)  # Supervise at T=1, 4, 8, 16!
    t_train0 = time.perf_counter()
    if not smoke and probe_ckpt_path.is_file():
        probe.load_state_dict(torch.load(probe_ckpt_path, map_location=device, weights_only=True))
    else:
        for _ep in range(epochs):
            probe.train()
            for scenes_u8, labels in loader_tr:
                yield_if_gpu_contended(check_util=False, require_nvml=True)
                bsz = scenes_u8.shape[0]
                scenes_u8 = scenes_u8.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                fx = torch.randint(0, scene_px, (bsz, 16, 2), device=device, dtype=torch.long)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c_state = model.m.start(bsz)
                    feats: list[Any] = []
                    for k in range(16):
                        f_tok, g_tok = model.glimpser(scenes_u8, fx[:, k], side=None)
                        c_state, _ = model.m.glimpse(c_state, f_tok, g_tok, model.passes)
                        if k in sup_steps:
                            feats.append(
                                model.std.invert(model.m.predict(c_state).float()).view(bsz, grid, grid, embed_dim)
                            )
                # Split probe + 512x512 bilinear upsample into <=32 micro-chunks so
                # B * 150 * 512 * 512 stays strictly below INT32_MAX (2^31 - 1) in CUDA backward.
                opt.zero_grad(set_to_none=True)
                n_chunks = math.ceil(bsz / 32)
                for c0 in range(0, bsz, 32):
                    c1 = min(bsz, c0 + 32)
                    lbl_sub = labels[c0:c1]
                    chunk_loss = sum(
                        F.cross_entropy(
                            F.interpolate(
                                probe(ft[c0:c1]), size=(scene_px, scene_px), mode="bilinear", align_corners=False
                            ),
                            lbl_sub,
                            ignore_index=255,
                        )
                        for ft in feats
                    ) / float(len(feats) * n_chunks)
                    chunk_loss.backward()
                opt.step()
                sched.step()
        if not smoke:
            torch.save(probe.state_dict(), probe_ckpt_path)
    train_sec = time.perf_counter() - t_train0
    projected_16ep_min = (train_sec * (20210.0 / max(1, len(train_pairs))) * (16.0 / float(epochs))) / 60.0

    # Evaluate T=1, 4, 8, 16 on ADE20K val
    probe.eval()
    ds_val = _ScaleJitterADE20K(val_pairs, train=False)
    loader_val = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    meters = {t: av_mod.MeanIoUMeter(150, 255, device=device) for t in (1, 4, 8, 16)}
    rng_val = torch.Generator(device=device).manual_seed(20261209)
    with torch.no_grad():
        for scenes_u8, labels in loader_val:
            bsz = scenes_u8.shape[0]
            scenes_u8 = scenes_u8.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            fx = torch.randint(0, scene_px, (bsz, 16, 2), generator=rng_val, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c_state = model.m.start(bsz)
                for k in range(16):
                    f_tok, g_tok = model.glimpser(scenes_u8, fx[:, k], side=None)
                    c_state, _ = model.m.glimpse(c_state, f_tok, g_tok, model.passes)
                    t_cur = k + 1
                    if t_cur in meters:
                        ft = model.std.invert(model.m.predict(c_state).float()).view(bsz, grid, grid, embed_dim)
                        logits = F.interpolate(
                            probe(ft), size=(scene_px, scene_px), mode="bilinear", align_corners=False
                        )
                        meters[t_cur].update(logits.argmax(dim=1), labels)

    miou_by_t = {f"T{t}": round(float(meters[t].compute_pct()), 2) for t in (1, 4, 8, 16)}
    del model, probe
    release_cuda_memory()

    out = {
        "model_id": "Small-ML/aViT (avit_dinov2_vitb14_reg_512.pt)",
        "probe_config": "LN+Drop(0.1)+BN2d+Conv1x1, ScaleJitter[0.5,2.0]+hflip, lr=0.003, wd=1e-4, sup T=(1,4,8,16)",
        "epochs": epochs,
        "n_train": len(train_pairs),
        "n_val": len(val_pairs),
        "train_wall_sec": round(train_sec, 2),
        "projected_full_16ep_min": round(projected_16ep_min, 2),
        "ade20k_val_miou_pct": miou_by_t,
    }
    _atomic_write_json(ckpt_dir / "wave_parity_avit.json", out)
    return out


# ---------------------------------------------------------------------------
# Wave Merge: Assemble & Validate Sanitized Phase 1 Parity JSON
# ---------------------------------------------------------------------------
def _merge_parity_waves(
    *,
    ckpt_dir: Path,
    output_parity: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    de_w = json.loads((ckpt_dir / "wave_parity_deepeyes.json").read_text(encoding="utf-8"))
    seal_w = json.loads((ckpt_dir / "wave_parity_seal.json").read_text(encoding="utf-8"))
    avit_w = json.loads((ckpt_dir / "wave_parity_avit.json").read_text(encoding="utf-8"))

    now_iso = datetime.now(timezone.utc).isoformat()
    parity_payload: dict[str, Any] = {
        "experiment_id": "phase1-parity-verification",
        "schema_version": "p2_00_v3_parity.0",
        "timestamp_utc": now_iso,
        "manifest_v2": str(manifest_path),
        "u1_certification": U1Certification.TIER1_FUNCTIONAL_ONLY.value,
        "provenance": {
            "deepeyes": [SupervisionTag.IMAGE_LABEL.value],
            "seal": [SupervisionTag.GT_BBOX.value, SupervisionTag.IMAGE_LABEL.value],
            "avit_probe": [SupervisionTag.IMAGE_LABEL.value],
        },
        "passive_baseline": {
            "deepeyes_vstar_448_only_acc_pct": float(de_w["u2_true_448px_relocalization_vstar"]["acc_448_only_pct"]),
            "seal_vstar_t0_raw_acc_pct": float(seal_w["t0_expand2square_parity"]["vstar_bench"]["t0_raw_img_acc_pct"]),
        },
        "fixed_T": {
            "deepeyes_vstar_448_only_acc_pct": float(de_w["u2_true_448px_relocalization_vstar"]["acc_448_only_pct"]),
            "seal_vstar_t0_expand2square_acc_pct": float(
                seal_w["t0_expand2square_parity"]["vstar_bench"]["t0_expand2square_acc_pct"]
            ),
            "avit_ade20k_t1_miou_pct": float(avit_w["ade20k_val_miou_pct"]["T1"]),
        },
        "chance_floor": 0.25,
        "parity_deepeyes": de_w,
        "parity_seal": seal_w,
        "parity_avit": avit_w,
    }

    assert_no_null_or_nonfinite(parity_payload, path="phase1_parity_verification", allow_none=False)
    assert_complete_benchmark_report(parity_payload, require_quiescent_u1=False)

    _atomic_write_json(output_parity, parity_payload)
    print(f"[MERGE] Wrote {output_parity} (all invariants PASSED)")
    return parity_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Parity Verification (DeepEyes, SEAL, aViT)")
    parser.add_argument(
        "--wave",
        required=True,
        choices=["check_quiescence", "parity_deepeyes", "parity_seal", "parity_avit", "merge", "all"],
    )
    parser.add_argument("--manifest", type=Path, default=Path("results/manifests/vlm_balanced_canonical.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/phase1_parity"))
    parser.add_argument("--output", type=Path, default=Path("results/phase2/phase1_parity_verification.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--purge-hf-cache", action="store_true")
    args = parser.parse_args(argv)

    if args.wave == "check_quiescence":
        q = check_gpu_quiescence()
        print(json.dumps(q.to_dict(), indent=2))
        return 0 if q.is_quiescent else EXIT_CODE_CONTENTION_YIELD

    data_root = resolve_data_root()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.wave in ("parity_deepeyes", "all"):
            _run_parity_deepeyes_wave(
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave == "parity_seal":
            _run_parity_seal_wave(
                manifest=manifest,
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
                purge_hf_cache=args.purge_hf_cache,
            )
        if args.wave in ("parity_avit", "all"):
            _run_parity_avit_wave(
                data_root=data_root,
                ckpt_dir=args.ckpt_dir,
                smoke=args.smoke,
            )
        if args.wave in ("merge", "all"):
            _merge_parity_waves(
                ckpt_dir=args.ckpt_dir,
                output_parity=args.output,
                manifest_path=args.manifest,
            )
    except GPUContentionError as exc:
        print(f"[YIELD] {exc}", file=sys.stderr)
        return EXIT_CODE_CONTENTION_YIELD

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
