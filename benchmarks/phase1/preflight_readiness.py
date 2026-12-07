"""Phase 1 Pure-CPU Pre-Flight Readiness Audit (Zero GPU).

Verifies before Phase 1 Gate 1:
1. Live GitHub repo accessibility, HuggingFace checkpoint availability, gated status,
   and exact decimal-GB / binary-GiB disk footprints for the Decision 2 mainstream cohort.
2. `lab-pro6000` Python/PyTorch/CUDA/transformers/timm/accelerate/vllm runtime versions
   and NVMe storage headroom (strictly `CUDA_VISIBLE_DEVICES=""`).
3. STSD `diag_a_stsd_mil_artifacts.pt` exact video-sequence IDs, frame-adjacency leakage
   between `Set1_train` and `Set1_cal`, sequence-disjoint split feasibility, and exact
   `(y_center, x_center)` GT bbox distributions for `Set1` vs. `Set2` (pure CPU).
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _http_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "phase1-preflight/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"status": resp.status, "data": json.loads(resp.read().decode("utf-8"))}
    except urllib.error.HTTPError as e:
        return {"status": int(e.code), "error": str(e)}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"status": -1, "error": str(e)}


def probe_github_repo(owner_repo: str) -> dict[str, Any]:
    res = _http_json(f"https://api.github.com/repos/{owner_repo}")
    if res.get("status") == 200:
        d = res["data"]
        return {
            "repo": owner_repo,
            "http_status": 200,
            "stars": int(d.get("stargazers_count", 0)),
            "default_branch": str(d.get("default_branch", "")),
            "pushed_at": str(d.get("pushed_at", "")),
        }
    return {"repo": owner_repo, "http_status": res.get("status", -1), "error": res.get("error", "")}


def probe_hf_model(repo_id: str) -> dict[str, Any]:
    res = _http_json(f"https://huggingface.co/api/models/{repo_id}?blobs=true")
    if res.get("status") == 200:
        d = res["data"]
        siblings = d.get("siblings", [])
        total_bytes = sum(int(s.get("size", 0) or 0) for s in siblings)
        weight_bytes = sum(
            int(s.get("size", 0) or 0)
            for s in siblings
            if any(str(s.get("rfilename", "")).endswith(ext) for ext in (".safetensors", ".bin", ".pt", ".pth"))
        )
        return {
            "hf_id": repo_id,
            "http_status": 200,
            "gated": bool(d.get("gated", False)),
            "num_files": len(siblings),
            "total_gb_decimal": round(total_bytes / 1e9, 3),
            "total_gib_binary": round(total_bytes / (1024**3), 3),
            "weights_gb_decimal": round(weight_bytes / 1e9, 3),
        }
    return {"hf_id": repo_id, "http_status": res.get("status", -1), "error": res.get("error", "")}


def probe_remote_env_and_stsd() -> dict[str, Any]:
    remote_py = r"""
import json, os, re, subprocess, sys, urllib.error, urllib.request
import numpy as np
import torch

def _http_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "phase1-preflight/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"status": resp.status, "data": json.loads(resp.read().decode("utf-8"))}
    except urllib.error.HTTPError as e:
        return {"status": int(e.code), "error": str(e)}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"status": -1, "error": str(e)}

gh_repos = [
    "penghao-wu/vstar",
    "Visual-Agent/DeepEyes",
    "saccharomycetes/mllms_know",
    "om-ai-lab/ZoomEye",
    "PKU-ICST-MIPL/DyFo_CVPR2025",
    "blackfeather-wang/GFNet-Pytorch",
    "LeapLabTHU/AdaptiveNN",
    "nmjfry/active-vision-transformers",
    "inclusionAI/Zooming-without-Zooming",
    "VisionOPD/Vision-OPD",
]
hf_models = [
    "craigwu/seal_vqa_7b",
    "craigwu/seal_vsm_7b",
    "ChenShawn/DeepEyes-7B",
    "Small-ML/aViT",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "facebook/dinov2-with-registers-base",
]

gh_out = []
for repo in gh_repos:
    r = _http_json(f"https://api.github.com/repos/{repo}")
    if r.get("status") == 200:
        d0 = r["data"]
        gh_out.append({"repo": repo, "http_status": 200, "stars": int(d0.get("stargazers_count", 0)), "pushed_at": str(d0.get("pushed_at", ""))})
    else:
        gh_out.append({"repo": repo, "http_status": r.get("status", -1), "error": r.get("error", "")})

hf_out = []
for hid in hf_models:
    r = _http_json(f"https://huggingface.co/api/models/{hid}?blobs=true")
    if r.get("status") == 200:
        d0 = r["data"]
        sibs = d0.get("siblings", [])
        tot = sum(int(s.get("size", 0) or 0) for s in sibs)
        hf_out.append({
            "hf_id": hid,
            "http_status": 200,
            "gated": bool(d0.get("gated", False)),
            "num_files": len(sibs),
            "total_gb_decimal": round(tot / 1e9, 3),
            "total_gib_binary": round(tot / (1024**3), 3),
        })
    else:
        hf_out.append({"hf_id": hid, "http_status": r.get("status", -1), "error": r.get("error", "")})

env = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda_version": str(torch.version.cuda),
}
for pkg in ["transformers", "timm", "accelerate", "vllm", "qwen_vl_utils", "einops", "scipy", "sklearn", "PIL"]:
    try:
        mod = __import__(pkg)
        env[pkg] = getattr(mod, "__version__", "installed")
    except Exception:
        env[pkg] = "NOT_INSTALLED"

df_out = subprocess.check_output(["df", "-h", os.environ.get("AVBENCH_DATA_ROOT", "./data")]).decode().strip().splitlines()
du_out = subprocess.check_output(["du", "-sh", os.environ.get("AVBENCH_DATA_ROOT", "./data")]).decode().strip()
env["df_active_vision_exp"] = df_out[-1] if df_out else ""
env["du_active_vision_exp"] = du_out

d = torch.load(os.path.join(os.environ.get("AVBENCH_DATA_ROOT", "./data"), "results/diag_a_stsd_mil_artifacts.pt"), map_location="cpu", weights_only=False)

def parse_stsd_name(fn):
    base = fn.split("/")[-1]
    # Try common STSD filename patterns like 1277381674Image000001.jpg or Set1Part0/1277381674Image000001.jpg
    parts = fn.split("/")
    folder = parts[-2] if len(parts) >= 2 else "root"
    m = re.match(r"^(\d+)Image(\d+)", base)
    if m:
        return f"{folder}:{m.group(1)}", int(m.group(2))
    m2 = re.match(r"^([A-Za-z0-9_-]+?)(\d+)\.[A-Za-z]+$", base)
    if m2:
        return f"{folder}:{m2.group(1)}", int(m2.group(2))
    return folder, -1

stsd = {"sample_filenames": {}, "sequences_per_split": {}, "temporal_adjacency": {}, "bbox_geometry": {}}
parsed = {}
for sp in ["Set1_train", "Set1_cal", "Set2"]:
    fns = list(d["splits"][sp]["filenames"])
    stsd["sample_filenames"][sp] = fns[:5]
    p = [parse_stsd_name(f) for f in fns]
    parsed[sp] = p
    seqs = {}
    for seq_id, frame_no in p:
        seqs.setdefault(seq_id, []).append(frame_no)
    stsd["sequences_per_split"][sp] = {
        "n_frames": len(fns),
        "n_distinct_sequences": len(seqs),
        "top_sequences": {k: len(v) for k, v in sorted(seqs.items(), key=lambda kv: -len(kv[1]))[:10]},
    }

# Compute temporal adjacency between Set1_cal and Set1_train
tr_by_seq = {}
for seq_id, fno in parsed["Set1_train"]:
    tr_by_seq.setdefault(seq_id, []).append(fno)
for k in tr_by_seq:
    tr_by_seq[k] = np.sort(np.array(tr_by_seq[k], dtype=np.int64))

shared_seqs = sorted(set(tr_by_seq.keys()) & set(s for s, _ in parsed["Set1_cal"]))
min_dists = []
for seq_id, fno in parsed["Set1_cal"]:
    if seq_id in tr_by_seq and fno >= 0:
        arr = tr_by_seq[seq_id]
        min_dists.append(int(np.min(np.abs(arr - fno))))
    else:
        min_dists.append(999999)
md = np.array(min_dists, dtype=np.int64)
stsd["temporal_adjacency"]["Set1_cal_vs_Set1_train"] = {
    "n_cal": int(len(md)),
    "n_shared_sequences": int(len(shared_seqs)),
    "pct_cal_in_shared_seq": round(float(np.mean(md < 999999) * 100.0), 2),
    "pct_cal_within_1_frame": round(float(np.mean(md <= 1) * 100.0), 2),
    "pct_cal_within_5_frames": round(float(np.mean(md <= 5) * 100.0), 2),
    "pct_cal_within_20_frames": round(float(np.mean(md <= 20) * 100.0), 2),
    "median_frame_gap_to_nearest_train": float(np.median(md[md < 999999])) if np.any(md < 999999) else -1.0,
}

# Compute exact (y_center, x_center) normalized [0, 1] GT bbox distributions for Set1 vs Set2
img_h, img_w = d["meta"]["img_hw"]
for group_name, sp_list in [("Set1_all", ["Set1_train", "Set1_cal"]), ("Set2", ["Set2"])]:
    yc_list, xc_list, area_list = [], [], []
    for sp in sp_list:
        labels = d["splits"][sp]["labels"].numpy()
        boxes = d["splits"][sp]["bboxes_xyxy"]
        for i, lbl in enumerate(labels):
            if int(lbl) > 0:
                b = boxes[i]
                if hasattr(b, "tolist"):
                    b = b.tolist()
                # Handle single box [x1,y1,x2,y2] or list of boxes
                if len(b) == 4 and isinstance(b[0], (int, float)):
                    b_iter = [b]
                else:
                    b_iter = b
                for bb in b_iter:
                    if len(bb) == 4 and (bb[2] > bb[0]) and (bb[3] > bb[1]):
                        x1, y1, x2, y2 = bb
                        xc_list.append(0.5 * (x1 + x2) / img_w)
                        yc_list.append(0.5 * (y1 + y2) / img_h)
                        area_list.append(((x2 - x1) * (y2 - y1)) / (img_w * img_h) * 100.0)
    yc = np.array(yc_list, dtype=np.float64)
    xc = np.array(xc_list, dtype=np.float64)
    ar = np.array(area_list, dtype=np.float64)
    stsd["bbox_geometry"][group_name] = {
        "n_boxes": int(len(yc)),
        "y_center": {
            "mean": round(float(yc.mean()), 4), "std": round(float(yc.std()), 4),
            "p10": round(float(np.percentile(yc, 10)), 4), "median": round(float(np.median(yc)), 4), "p90": round(float(np.percentile(yc, 90)), 4),
        },
        "x_center": {
            "mean": round(float(xc.mean()), 4), "std": round(float(xc.std()), 4),
            "p10": round(float(np.percentile(xc, 10)), 4), "median": round(float(np.median(xc)), 4), "p90": round(float(np.percentile(xc, 90)), 4),
        },
        "area_pct": {
            "median": round(float(np.median(ar)), 4), "mean": round(float(ar.mean()), 4),
        },
    }

print(json.dumps({"github_repos": gh_out, "hf_models": hf_out, "remote_env": env, "stsd_audit": stsd}))
"""
    cmd = ["ssh", "lab-pro6000", "CUDA_VISIBLE_DEVICES='' ~/active-vision-exp/.venv/bin/python -"]
    raw = subprocess.check_output(cmd, input=remote_py.encode("utf-8"), timeout=60).decode("utf-8").strip()
    return json.loads(raw)


def main() -> None:
    report: dict[str, Any] = {
        "meta": {"device": "cpu_only_CUDA_VISIBLE_DEVICES_empty", "purpose": "Phase 1 Pre-Flight Readiness"},
    }
    remote = probe_remote_env_and_stsd()
    report.update(remote)

    out_path = Path("experiments/results/phase1_preflight_readiness.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
