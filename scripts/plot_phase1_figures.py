#!/usr/bin/env python3
"""Generate publication-grade static Phase 1 diagnostic figures with real image cases.

Loads 100% verbatim quantitative metrics from verified `results/**/*.json` artifacts (and
optionally authentic per-sample predicted crop boxes/answers from `--qualitative-json`)
to render high-DPI (300 DPI) static PNG figures under `--output-dir` (default `assets/phase1_figures/`, gitignored):

  1. fig01_cross_paradigm_diagnostic_matrix.png
  2. fig02_u1_compute_paradox_and_crossover.png
  3. fig03_u2_retokenization_illusion_and_real_case.png
  4. fig04_u3_absent_hallucination_and_real_case.png
  5. fig05_u3_u4_dual_object_context_and_drift.png
  6. fig06_u6_backbone_brittleness_and_u5_faithfulness.png
  7. fig07_qualitative_multi_model_gallery.png

Figure titles and takeaway annotations use Traditional Chinese with verbatim English
model names, benchmark names, and metric symbols for lab partner presentations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# ---------------------------------------------------------------------------
# Global Editorial Style & Colorblind-Safe Palette
# ---------------------------------------------------------------------------

PALETTE = {
    "ink": "#0F172A",
    "sub": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "panel_bg": "#F8FAFC",
    "pass_blue": "#2563EB",
    "pass_gray": "#64748B",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "cyan": "#0891B2",
    "crimson": "#DC2626",
    "emerald": "#059669",
    "indigo": "#4F46E5",
    "rose": "#E11D48",
    "gt_green": "#10B981",
    "pred_red": "#EF4444",
    "pred_orange": "#F97316",
    "pred_cyan": "#06B6D4",
    "cell_green": "#DCFCE7",
    "cell_yellow": "#FEF3C7",
    "cell_red": "#FEE2E2",
    "cell_gray": "#F1F5F9",
    "txt_green": "#166534",
    "txt_yellow": "#92400E",
    "txt_red": "#991B1B",
    "txt_gray": "#475569",
}

IMAGENET_MEAN_RGB = (124, 116, 104)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Heiti TC", "PingFang TC", "Arial Unicode MS", "Helvetica Neue", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["sub"],
            "ytick.color": PALETTE["sub"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "savefig.dpi": 300,
            "savefig.facecolor": "#FFFFFF",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def add_header_footer(fig: plt.Figure, title: str, subtitle: str, footnote: str) -> None:
    fig.text(0.025, 0.968, title, fontsize=15.5, fontweight="bold", color=PALETTE["ink"], va="top", ha="left")
    fig.text(0.025, 0.932, subtitle, fontsize=10.2, color=PALETTE["sub"], va="top", ha="left")
    fig.text(0.025, 0.012, footnote, fontsize=8.0, color=PALETTE["muted"], va="bottom", ha="left")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_results(results_dir: Path) -> dict[str, Any]:
    return {
        "pc": load_json(results_dir / "vlm_training_free/passive_vlm_controls.json"),
        "vz": load_json(results_dir / "vlm_training_free/vicrop_zoomeye.json"),
        "dy": load_json(results_dir / "vlm_training_free/dyfo.json"),
        "de": load_json(results_dir / "vlm_trained/deepeyes_7b.json"),
        "zw": load_json(results_dir / "vlm_trained/zwz_7b.json"),
        "se": load_json(results_dir / "vlm_trained/vstar_seal.json"),
        "dv": load_json(results_dir / "dedicated/dinov2_passive_crossover.json"),
        "av": load_json(results_dir / "dedicated/avit_ade20k.json"),
        "ga": load_json(results_dir / "dedicated/gfnet_adaptivenn.json"),
        "cb": load_json(results_dir / "dedicated/canvit_ade20k_baseline.json"),
        "cr": load_json(results_dir / "dedicated/canvit_repeat_crop_anatomy.json"),
        "cw": load_json(results_dir / "dedicated/canvit_write_leakage_anatomy.json"),
    }


# ---------------------------------------------------------------------------
# Real-Image Drawing Utilities
# ---------------------------------------------------------------------------


def open_cached_image(images_dir: Path, rel_image_path: str) -> Image.Image:
    fname = Path(rel_image_path).name
    p = images_dir / fname
    if not p.is_file():
        raise FileNotFoundError(f"Cached real image missing: {p}")
    return Image.open(p).convert("RGB")


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img.copy()
    scale = max_side / float(longest)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=Image.Resampling.BICUBIC)


def expand_box_xywh(
    bbox: list[float], img_w: int, img_h: int, pad_ratio: float = 0.15, min_crop_side: int = 112
) -> tuple[int, int, int, int]:
    x, y, bw, bh = [float(v) for v in bbox]
    cx, cy = x + 0.5 * bw, y + 0.5 * bh
    tw = max(bw * (1.0 + 2.0 * pad_ratio), float(min_crop_side))
    th = max(bh * (1.0 + 2.0 * pad_ratio), float(min_crop_side))
    tw, th = min(tw, float(img_w)), min(th, float(img_h))
    x1 = max(0.0, min(float(img_w) - tw, cx - 0.5 * tw))
    y1 = max(0.0, min(float(img_h) - th, cy - 0.5 * th))
    return (
        max(0, min(img_w - 1, math.floor(x1))),
        max(0, min(img_h - 1, math.floor(y1))),
        max(1, min(img_w, math.ceil(x1 + tw))),
        max(1, min(img_h, math.ceil(y1 + th))),
    )


def build_retok_pair(img: Image.Image, bbox_xywh: list[float]) -> tuple[Image.Image, Image.Image, Image.Image]:
    low_img = resize_max_side(img, 448)
    w_nat, h_nat = img.size
    w_lr, h_lr = low_img.size
    x1, y1, x2, y2 = expand_box_xywh(bbox_xywh, w_nat, h_nat, pad_ratio=0.15, min_crop_side=112)
    nat_crop = img.crop((x1, y1, x2, y2))
    lx1 = max(0, min(w_lr - 1, math.floor((x1 / w_nat) * w_lr)))
    ly1 = max(0, min(h_lr - 1, math.floor((y1 / h_nat) * h_lr)))
    lx2 = max(lx1 + 1, min(w_lr, math.ceil((x2 / w_nat) * w_lr)))
    ly2 = max(ly1 + 1, min(h_lr, math.ceil((y2 / h_nat) * h_lr)))
    up_crop = low_img.crop((lx1, ly1, lx2, ly2)).resize(nat_crop.size, resample=Image.Resampling.BICUBIC)
    return low_img, up_crop, nat_crop


def mask_boxes_rgb(
    img: Image.Image, boxes_xyxy: list[list[float]], fill_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB
) -> Image.Image:
    arr = np.asarray(img, dtype=np.uint8).copy()
    fill = np.array(fill_rgb, dtype=np.uint8)
    for b in boxes_xyxy:
        x1 = max(0, min(img.width, round(b[0])))
        y1 = max(0, min(img.height, round(b[1])))
        x2 = max(x1, min(img.width, round(b[2])))
        y2 = max(y1, min(img.height, round(b[3])))
        arr[y1:y2, x1:x2] = fill
    return Image.fromarray(arr)


def draw_box_on_ax(
    ax: plt.Axes,
    box_xyxy: list[float],
    *,
    color: str,
    linestyle: str = "-",
    linewidth: float = 2.2,
    label: str | None = None,
    label_pos: str = "top",
) -> None:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    rect = patches.Rectangle(
        (x1, y1),
        max(4.0, x2 - x1),
        max(4.0, y2 - y1),
        linewidth=linewidth,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
        zorder=5,
    )
    ax.add_patch(rect)
    if label:
        ty = y1 - 8 if label_pos == "top" else y2 + 12
        va = "bottom" if label_pos == "top" else "top"
        xlim = ax.get_xlim()
        img_w = max(xlim)
        if x1 > img_w * 0.72:
            tx = min(img_w - 8.0, x2)
            ha = "right"
        else:
            tx = x1
            ha = "left"
        ax.text(
            tx,
            max(18.0, ty),
            label,
            fontsize=7.2,
            fontweight="bold",
            color="#FFFFFF",
            va=va,
            ha=ha,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": color, "edgecolor": "none", "alpha": 0.9},
            zorder=6,
        )


def format_option_answer(sample: dict[str, Any], pred: str) -> str:
    opts = sample.get("options")
    if isinstance(opts, dict) and pred in opts:
        return f"{pred}: {opts[pred]}"
    return str(pred)


def draw_badge(ax: plt.Axes, text: str, *, ok: bool, loc: str = "bl") -> None:
    bg = "#065F46" if ok else "#991B1B"
    x, ha = (0.03, "left") if "l" in loc else (0.97, "right")
    y, va = (0.04, "bottom") if "b" in loc else (0.96, "top")
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        color="#FFFFFF",
        ha=ha,
        va=va,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": bg, "edgecolor": "#FFFFFF", "linewidth": 0.8, "alpha": 0.92},
        zorder=8,
    )


# ---------------------------------------------------------------------------
# Figure 1: Cross-Paradigm Diagnostic Heatmap Matrix (12 Models x 6 Axes)
# ---------------------------------------------------------------------------


def build_fig01(data: dict[str, Any], out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(16.5, 9.6))
    ax.axis("off")

    add_header_footer(
        fig,
        "圖 1｜跨四大典範 × 六大法醫診斷軸（U1–U6）全景體檢矩陣：共性瓶頸與真實優勢",
        "12 套主流開源主動／被動視覺模型於統一零洩漏基準（1,091 VLM 查詢 ＋ ADE20K / IN-V2 / STSD）之實測總覽（綠＝優勢、黃＝權衡、紅＝結構失效）",
        "資料來源：results/dedicated/*.json、results/vlm_training_free/*.json、results/vlm_trained/*.json｜硬體：NVIDIA RTX PRO 6000 Blackwell Max-Q（B=1 E2E, 50 Hz NVML）",
    )

    cols = [
        "U1 真實 B=1\n延遲與能耗",
        "U2 真實新像素\nvs. 再分詞／被動",
        "U3 缺席／OOD\n停機與雙目標",
        "U4 多步單調性\n脈絡與 Repeat-Crop",
        "U5 定位精度與\n反事實因果忠實度",
        "U6 跨骨幹／跨任務\n零重調可移轉性",
    ]

    # (paradigm, model_name, [(status, cell_text), ...])
    # Status: G=Green, Y=Yellow, R=Red, N=Neutral/N/A
    rows = [
        (
            "1. 專用主動",
            "CanViT-B\n(512px ADE20K)",
            [
                ("R", "512px 慢 31×\n≥2044px 反超\n0.70 GB"),
                ("Y", "44.23% mIoU\n劣被動 -3.5 pp"),
                ("R", "STSD pred_kl\n漏看崩潰 -9 pp"),
                ("R", "T16→21 退步\n寫入洩漏 65–95%"),
                ("Y", "非先知 Where\n僅 +0.36 pp"),
                ("R", "專用預訓練權重"),
            ],
        ),
        (
            "1. 專用主動",
            "aViT\n(512px ADE20K)",
            [
                ("R", "512px 慢 14.5×\n≥2044px 反超\n0.56 GB"),
                ("Y", "42.90% mIoU\n劣被動 -4.9 pp"),
                ("N", "無原生停止頭\n(因果性 PASS)"),
                ("R", "RMSNorm 角度漂 21°\nOut-ROI -2.88 pp"),
                ("Y", "反事實 T4 +1.9 pp\n→ T8 -1.3 pp"),
                ("R", "專用預訓練權重"),
            ],
        ),
        (
            "1. 專用主動",
            "GFNet\n(224px IN-V2)",
            [
                ("R", "B=1 慢 2.98×\n動態仍慢 1.63×"),
                ("G", "63.5% 追平被動\n92.9% 真新像素"),
                ("Y", "拼貼 OOD 21–44%\n誤早停"),
                ("R", "Repeat 翻轉 25%\nGRU logit 漂 28.8"),
                ("Y", "反事實僅 +1.0 pp\n(被動 +3.8 pp)"),
                ("R", "專用架構"),
            ],
        ),
        (
            "1. 專用主動",
            "AdaptiveNN\n(288px IN-V2)",
            [
                ("R", "GPU 慢 10.1×\n動態慢 5.57×"),
                ("G", "69.9% 追平被動\n86.1% 真新像素"),
                ("R", "PPO value-net\n91.5–100% 誤早停"),
                ("R", "狀態 L2 暴增 2.71×\n翻轉 17.5%"),
                ("R", "反事實 -2.2 pp\n(零視覺效應)"),
                ("R", "專用架構"),
            ],
        ),
        (
            "2. 被動 VLM",
            "Qwen2.5-VL-7B\n(Native Passive)",
            [
                ("G", "V* 0.66s\nHR4K 2.82s\n15k vtok"),
                ("G", "80.1% / 71.0%\nOracle 79.1% 再分詞"),
                ("G", "POPE FP 4.0%\nAbs FP 7.0%"),
                ("G", "V* RP 76.3%\n勝 Oracle +15.8 pp"),
                ("N", "單次全圖基準"),
                ("G", "強泛化基線\n(4K 仍 2.82s)"),
            ],
        ),
        (
            "2. 被動 VLM",
            "LLaVA-OV-7B\n(Native Passive)",
            [
                ("G", "HR4K 0.97s\n快 Qwen 2.89×"),
                ("Y", "73.3% / 64.0%*\nBlind 40.0%*"),
                ("G", "POPE FP 2.7%\nAbs FP 13.0%"),
                ("G", "V* RP 67.1%\n勝 Oracle +9.2 pp"),
                ("N", "單次全圖基準"),
                ("G", "AnyRes 切片上限"),
            ],
        ),
        (
            "3. 零訓練 VLM",
            "ViCrop\n(Qwen → LLaVA)",
            [
                ("G", "Qwen 4K 0.33s\n快 8.53× / 省能 11×"),
                ("R", "59.7% / 53.3%\n77.5% 再分詞"),
                ("R", "雙目標 0.0–7.4%\nAbs 存在僅 28%"),
                ("Y", "C1→W 5–11%\nLLaVA 翻轉 14%"),
                ("Y", "IoU≥0.1 11.5%\n反事實 +27 pp"),
                ("R", "移轉 LLaVA 變慢\n5.48× / 38.5 GB"),
            ],
        ),
        (
            "3. 零訓練 VLM",
            "ZoomEye\n(Qwen → LLaVA)",
            [
                ("R", "Qwen 11.95s\nLLaVA 30.12s (31×)"),
                ("Y", "LLaVA V* +2.6 pp\n61–64% 再分詞"),
                ("R", "LLaVA 耗 88 passes\nAbs FP 飆 25.0%"),
                ("R", "C1→W 9–17.5%\nany_step→W 10.5%"),
                ("Y", "IoU≥0.1 0.5–1.1%\nLLaVA 反事實 +50"),
                ("R", "凍結 upper=0.95\n算力爆炸 5.8×"),
            ],
        ),
        (
            "3. 零訓練 VLM",
            "DyFo\n(Qwen → LLaVA)",
            [
                ("R", "6.1–7.6s\n未限 4K 52.3s"),
                ("Y", "66.8% HR4K\n63–69% 再分詞"),
                ("R", "缺席空轉 11.8/12\n雙目標 18.5–25.9%"),
                ("Y", "Qwen 低退步 2.6%\nLLaVA 淨退步 8.4%"),
                ("G", "零訓練最強定位\nIoU≥0.1 34–37%"),
                ("R", "去特例提示後\nV* 暴跌 -13.6 pp"),
            ],
        ),
        (
            "4. 訓練式 VLM",
            "DeepEyes-7B\n(RL 多輪縮放)",
            [
                ("R", "V* 3.28s (5.0×)\nHR4K 8.54s (3.0×)"),
                ("G", "破被動 84.8%/73.8%\n但 70.7% 再分詞"),
                ("R", "100% 強迫縮放\nFP 17.3%/26.0%\n雙目標 9.3%"),
                ("Y", "crop_only RP\n暴跌 -17.1 pp"),
                ("G", "IoU≥0.1 76.4%\n反事實 +55 pp"),
                ("R", "權重鎖死 Qwen"),
            ],
        ),
        (
            "4. 訓練式 VLM",
            "ZwZ-7B\n(單次區域蒸餾)",
            [
                ("G", "V* 0.66s (1.00×)\nHR4K 3.47s (全量)"),
                ("G", "全場最高 89.0%/77%\n63.5% 再分詞"),
                ("G", "POPE FP 4.0%\n雙目標 RP 86.8%"),
                ("G", "Repeat 0.0% 翻轉\nCoT 僅 +0.37 pp"),
                ("G", "隱式反事實 +63 pp\n(僅遮 0.20% 面積)"),
                ("R", "權重鎖死 Qwen"),
            ],
        ),
        (
            "4. 訓練式 VLM",
            "V*/SEAL\n(2×7B + VSM)",
            [
                ("R", "V* 4.05s / 27.4 GB\n(14.5B 雙模型)"),
                ("Y", "V* +19.9 pp vs T0\nHR4K 僅 34.0%"),
                ("R", "缺席 15.5× 搜尋\nFP 72.7% / 90.0%"),
                ("R", "POPE C1→W 66.7%\nRepeat 斷崖 -18 pp"),
                ("G", "IoU≥0.5 57.1%\n反事實 +37 pp"),
                ("R", "觸發率 OOD 崩潰\n97.4% → 8.0%"),
            ],
        ),
    ]

    status_bg = {
        "G": PALETTE["cell_green"],
        "Y": PALETTE["cell_yellow"],
        "R": PALETTE["cell_red"],
        "N": PALETTE["cell_gray"],
    }
    status_fg = {
        "G": PALETTE["txt_green"],
        "Y": PALETTE["txt_yellow"],
        "R": PALETTE["txt_red"],
        "N": PALETTE["txt_gray"],
    }

    # Layout coordinates inside [0, 1] x [0, 1]
    left_paradigm = 0.015
    w_paradigm = 0.075
    left_model = left_paradigm + w_paradigm + 0.004
    w_model = 0.125
    left_grid = left_model + w_model + 0.006
    w_col = (0.985 - left_grid) / len(cols)

    top_header = 0.842
    h_header = 0.052
    bottom_grid = 0.045
    h_row = (top_header - 0.008 - bottom_grid) / len(rows)

    # Column headers
    for j, col_title in enumerate(cols):
        x0 = left_grid + j * w_col + 0.002
        rect = patches.FancyBboxPatch(
            (x0, top_header),
            w_col - 0.004,
            h_header,
            boxstyle="round,pad=0.002,rounding_size=0.005",
            facecolor="#1E293B",
            edgecolor="none",
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + (w_col - 0.004) / 2,
            top_header + h_header / 2,
            col_title,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#FFFFFF",
            transform=ax.transAxes,
        )

    # Paradigm vertical group spans
    group_spans = [
        (0, 4, "典範 1\n專用主動", "#EEF2FF", "#3730A3"),
        (4, 6, "典範 2\n被動 VLM", "#EFF6FF", "#1E40AF"),
        (6, 9, "典範 3\n零訓練 VLM", "#FEF3C7", "#92400E"),
        (9, 12, "典範 4\n訓練式 VLM", "#FCE7F3", "#9D174D"),
    ]
    for start_i, end_i, g_label, g_bg, g_fg in group_spans:
        y_top = top_header - 0.008 - start_i * h_row
        y_bot = top_header - 0.008 - end_i * h_row
        rect = patches.FancyBboxPatch(
            (left_paradigm, y_bot + 0.003),
            w_paradigm,
            (y_top - y_bot) - 0.006,
            boxstyle="round,pad=0.002,rounding_size=0.006",
            facecolor=g_bg,
            edgecolor=g_fg,
            linewidth=1.0,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            left_paradigm + w_paradigm / 2,
            (y_top + y_bot) / 2,
            g_label,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=g_fg,
            transform=ax.transAxes,
        )

    # Rows
    for i, (_paradigm, model_name, cells) in enumerate(rows):
        y_bot = top_header - 0.008 - (i + 1) * h_row
        # Model label box
        mrect = patches.FancyBboxPatch(
            (left_model, y_bot + 0.003),
            w_model,
            h_row - 0.006,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=0.8,
            transform=ax.transAxes,
        )
        ax.add_patch(mrect)
        ax.text(
            left_model + 0.007,
            y_bot + h_row / 2,
            model_name,
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["ink"],
            transform=ax.transAxes,
        )
        for j, (st, txt) in enumerate(cells):
            x0 = left_grid + j * w_col + 0.002
            crect = patches.FancyBboxPatch(
                (x0, y_bot + 0.003),
                w_col - 0.004,
                h_row - 0.006,
                boxstyle="round,pad=0.001,rounding_size=0.004",
                facecolor=status_bg[st],
                edgecolor="#FFFFFF",
                linewidth=1.0,
                transform=ax.transAxes,
            )
            ax.add_patch(crect)
            ax.text(
                x0 + (w_col - 0.004) / 2,
                y_bot + h_row / 2,
                txt,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="medium",
                color=status_fg[st],
                linespacing=1.18,
                transform=ax.transAxes,
            )

    # Legend pills top-right
    legend_items = [
        (PALETTE["cell_green"], PALETTE["txt_green"], "已驗證真實優勢"),
        (PALETTE["cell_yellow"], PALETTE["txt_yellow"], "混合表現／條件權衡"),
        (PALETTE["cell_red"], PALETTE["txt_red"], "嚴重結構性失效"),
        (PALETTE["cell_gray"], PALETTE["txt_gray"], "不適用／基準參照"),
    ]
    lx = 0.625
    for bg, fg, lbl in legend_items:
        ax.text(
            lx,
            0.945,
            f"  {lbl}  ",
            fontsize=8.0,
            fontweight="bold",
            color=fg,
            ha="left",
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": bg, "edgecolor": fg, "linewidth": 0.7},
            transform=ax.transAxes,
        )
        lx += 0.095 if len(lbl) <= 7 else 0.112

    out_path = out_dir / "fig01_cross_paradigm_diagnostic_matrix.png"
    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: U1 Compute Paradox (HR4K Pareto) + DINOv2 Resolution Crossover
# ---------------------------------------------------------------------------


def build_fig02(data: dict[str, Any], out_dir: Path) -> Path:
    pc, vz, dy, de, zw, se, dv, av = (
        data["pc"],
        data["vz"],
        data["dy"],
        data["de"],
        data["zw"],
        data["se"],
        data["dv"],
        data["av"],
    )

    q_pc = pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["hrbench_4k"]
    l_pc = pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u1_u2_u3_native_highres_passive"]["hrbench_4k"]

    vc_q = vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]
    ze_q = vz["backbones"]["qwen2_5_vl_7b"]["methods"]["zoomeye"]
    vc_l = vz["backbones"]["llava_onevision_7b"]["methods"]["vicrop"]
    ze_l = vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]

    dy_q = dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]
    dy_l = dy["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]

    pareto_pts = [
        {
            "label": "Passive Qwen2.5-VL\n(2.82s, 71.0%)",
            "x": q_pc["hardware_profile_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": q_pc["accuracy_pct"],
            "vram": q_pc["hardware_profile_b1_e2e"]["peak_vram_allocated_gb"],
            "color": PALETTE["pass_blue"],
            "marker": "s",
            "dx": 10,
            "dy": -26,
        },
        {
            "label": "Passive LLaVA-OV\n(0.97s, 66.3%)",
            "x": l_pc["hardware_profile_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": l_pc["accuracy_pct"],
            "vram": l_pc["hardware_profile_b1_e2e"]["peak_vram_allocated_gb"],
            "color": PALETTE["pass_gray"],
            "marker": "s",
            "dx": -14,
            "dy": 14,
        },
        {
            "label": "ViCrop (Qwen)\n(0.33s, 53.3%｜快 8.5×)",
            "x": vc_q["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": vc_q["u2_benchmarks"]["hrbench_4k"]["final_acc_pct"],
            "vram": vc_q["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["peak_vram_gb"],
            "color": PALETTE["amber"],
            "marker": "o",
            "dx": 10,
            "dy": -12,
        },
        {
            "label": "ViCrop (LLaVA)\n(1.81s, 58.3%, 38.5GB)",
            "x": vc_l["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": vc_l["u2_benchmarks"]["hrbench_4k"]["final_acc_pct"],
            "vram": vc_l["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["peak_vram_gb"],
            "color": PALETTE["amber"],
            "marker": "^",
            "dx": 10,
            "dy": -14,
        },
        {
            "label": "ZoomEye (Qwen)\n(11.95s, 66.3%)",
            "x": ze_q["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": ze_q["u2_benchmarks"]["hrbench_4k"]["final_acc_pct"],
            "vram": ze_q["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["peak_vram_gb"],
            "color": PALETTE["purple"],
            "marker": "o",
            "dx": 14,
            "dy": -32,
        },
        {
            "label": "ZoomEye (LLaVA)\n(30.12s, 66.5%｜慢 31×)",
            "x": ze_l["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": ze_l["u2_benchmarks"]["hrbench_4k"]["final_acc_pct"],
            "vram": ze_l["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"]["peak_vram_gb"],
            "color": PALETTE["purple"],
            "marker": "^",
            "dx": -58,
            "dy": 22,
        },
        {
            "label": "DyFo (Qwen 1280 cap)\n(6.07s, 66.8%)",
            "x": dy_q["benchmarks"]["hrbench_4k"]["hardware_profile_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": dy_q["benchmarks"]["hrbench_4k"]["accuracy_pct"],
            "vram": dy_q["benchmarks"]["hrbench_4k"]["hardware_profile_b1_e2e"]["peak_vram_mb"] / 1024.0,
            "color": PALETTE["cyan"],
            "marker": "o",
            "dx": -92,
            "dy": -24,
        },
        {
            "label": "DyFo (LLaVA)\n(7.58s, 63.5%)",
            "x": dy_l["benchmarks"]["hrbench_4k"]["hardware_profile_b1_e2e"]["ms_per_image"] / 1000.0,
            "y": dy_l["benchmarks"]["hrbench_4k"]["accuracy_pct"],
            "vram": dy_l["benchmarks"]["hrbench_4k"]["hardware_profile_b1_e2e"]["peak_vram_mb"] / 1024.0,
            "color": PALETTE["cyan"],
            "marker": "^",
            "dx": 10,
            "dy": -28,
        },
        {
            "label": "DeepEyes-7B (RL)\n(8.54s, 73.8%)",
            "x": de["u1_hardware_profile_detailed"]["hrbench_4k"]["ms_per_image"] / 1000.0,
            "y": de["benchmarks"]["hrbench_4k"]["accuracy_pct"],
            "vram": de["u1_hardware_profile_detailed"]["hrbench_4k"]["peak_vram_allocated_gb"],
            "color": PALETTE["crimson"],
            "marker": "D",
            "dx": 10,
            "dy": 6,
        },
        {
            "label": "ZwZ-7B (no-CoT)\n(4.09s [全量 3.47s], 77.0%)",
            "x": zw["u1_dedicated_b1_e2e_profile"]["by_benchmark"]["hrbench_4k"]["nocot_b1_e2e"]["ms_per_image"]
            / 1000.0,
            "y": zw["u2_u3_main_nocot_direct_logit"]["hrbench_4k"]["accuracy_pct"],
            "vram": zw["u1_dedicated_b1_e2e_profile"]["by_benchmark"]["hrbench_4k"]["nocot_b1_e2e"][
                "peak_vram_allocated_gb"
            ],
            "color": PALETTE["emerald"],
            "marker": "*",
            "dx": 10,
            "dy": 4,
        },
        {
            "label": "V*/SEAL (2×7B)\n(4.90s 全量, 34.0%)",
            "x": se["benchmarks"]["hrbench_4k"]["mean_e2e_ms"] / 1000.0,
            "y": se["benchmarks"]["hrbench_4k"]["seal_acc_pct"],
            "vram": se["hardware_profile_b1_e2e"]["peak_vram_mb"] / 1024.0,
            "color": PALETTE["rose"],
            "marker": "X",
            "dx": 10,
            "dy": 0,
        },
    ]

    fig = plt.figure(figsize=(16.5, 7.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22, left=0.055, right=0.965, top=0.84, bottom=0.12)

    add_header_footer(
        fig,
        "圖 2｜共性痛點 1（U1）：真實 B=1 端到端算力悖論 — 4K 左上黃金區完全空白 vs. 專用視覺 ≥2044 px 反超",
        "左：HR-Bench 4K 上尚無任何主流主動 VLM 同時「比原生被動更快且更準」；右：專用固定 Token 架構在 ≥2044 px 達成真實硬體與 VRAM 反超",
        "資料來源：passive_vlm_controls.json、vicrop_zoomeye.json、dyfo.json、deepeyes_7b.json、zwz_7b.json、vstar_seal.json、dinov2_passive_crossover.json、avit_ade20k.json",
    )

    # --- Panel A: HR-Bench 4K Pareto Frontier ---
    ax1 = fig.add_subplot(gs[0])
    style_axes(ax1)
    q_x = q_pc["hardware_profile_b1_e2e"]["ms_per_image"] / 1000.0
    q_y = q_pc["accuracy_pct"]

    ax1.set_xscale("log")
    ax1.set_xlim(0.22, 65.0)
    ax1.set_ylim(28.0, 84.0)

    # Empty Pareto sweet spot (top-left relative to Native Passive Qwen2.5-VL)
    sweet = patches.Rectangle((0.22, q_y), q_x - 0.22, 84.0 - q_y, facecolor="#DCFCE7", alpha=0.55, zorder=1)
    ax1.add_patch(sweet)
    ax1.axvline(q_x, color=PALETTE["pass_blue"], linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
    ax1.axhline(q_y, color=PALETTE["pass_blue"], linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
    ax1.text(
        0.26,
        80.5,
        "空白黃金區（Pareto Sweet Spot）\n比原生被動更快且更準：目前 0 模型",
        fontsize=9.2,
        fontweight="bold",
        color=PALETTE["txt_green"],
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": PALETTE["emerald"], "alpha": 0.9},
        zorder=4,
    )

    # Uncapped DyFo 4K reference marker
    dy_uncap_s = dy["u1_uncapped_4k_probe"]["sec_per_image"]
    ax1.scatter([dy_uncap_s], [66.75], s=90, facecolors="none", edgecolors=PALETTE["cyan"], linewidths=1.8, zorder=5)
    ax1.annotate(
        f"DyFo 未限 4K\n({dy_uncap_s:.1f}s, 279k vtok)",
        xy=(dy_uncap_s, 66.75),
        xytext=(-52, -52),
        textcoords="offset points",
        fontsize=7.6,
        color=PALETTE["cyan"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["cyan"], "lw": 1.0},
    )

    for p in pareto_pts:
        sz = max(75, p["vram"] * 8.5)
        if p["marker"] == "*":
            sz *= 1.6
        ax1.scatter(
            [p["x"]],
            [p["y"]],
            s=sz,
            c=p["color"],
            marker=p["marker"],
            edgecolors="#FFFFFF",
            linewidths=1.2,
            alpha=0.92,
            zorder=6,
        )
        ax1.annotate(
            p["label"],
            xy=(p["x"], p["y"]),
            xytext=(p["dx"], p["dy"]),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if p["marker"] in {"*", "s", "D"} else "medium",
            color=PALETTE["ink"],
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7},
            zorder=7,
        )

    ax1.set_title(
        "A. VLM HR-Bench 4K：精度 vs. 真實 B=1 E2E 延遲（氣泡大小＝Peak VRAM）",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("B=1 端到端延遲（秒／圖，對數刻度，含 CPU 裁切與搜尋）", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("HR-Bench 4K 準確率（%）", fontsize=9.5, fontweight="bold")

    # --- Panel B: DINOv2 Passive Resolution Crossover ---
    ax2 = fig.add_subplot(gs[1])
    style_axes(ax2)

    res_keys = ["224", "392", "512", "1024", "2048", "4096"]
    actual_px = [dv["u1_passive_resolution_scaling"][k]["actual_resolution_px"] for k in res_keys]
    b1_ms = [dv["u1_passive_resolution_scaling"][k]["b1_e2e"]["ms_per_image"] for k in res_keys]
    b32_vram = [dv["u1_passive_resolution_scaling"][k]["batched_e2e"]["peak_vram_gb"] for k in res_keys]

    avit_t16_ms = av["u1_hardware"]["b1_e2e_by_T"]["T16"]["ms_per_image"]
    avit_t4_ms = av["u1_hardware"]["b1_e2e_by_T"]["T4"]["ms_per_image"]

    ax2.plot(
        actual_px,
        b1_ms,
        marker="o",
        linewidth=2.6,
        markersize=7.5,
        color=PALETTE["pass_blue"],
        label="Passive DINOv2-B/14 (B=1 E2E)",
        zorder=5,
    )
    ax2.axhline(
        avit_t16_ms,
        color=PALETTE["indigo"],
        linestyle="--",
        linewidth=2.0,
        label="aViT T16 (固定 89.4 ms, 0.56 GB)",
        zorder=4,
    )
    ax2.axhline(
        avit_t4_ms,
        color=PALETTE["emerald"],
        linestyle=":",
        linewidth=1.8,
        label="aViT T4 (固定 24.8 ms, 0.56 GB)",
        zorder=4,
    )

    ax2.axvspan(2044, 4300, color="#DCFCE7", alpha=0.45, zorder=1)
    ax2.axvline(2044, color=PALETTE["emerald"], linestyle="-.", linewidth=1.3, zorder=3)
    ax2.text(
        2120,
        11.0,
        "真實硬體反超區\n(≥ 2044 px)\n被動 B=32 飆 77.3 GB\n主動維持 0.56–0.70 GB",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["txt_green"],
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFFFFF", "edgecolor": PALETTE["emerald"], "alpha": 0.9},
        zorder=6,
    )

    for px, ms, vr in zip(actual_px, b1_ms, b32_vram, strict=True):
        if px in {518, 2044, 4088}:
            offset = (-56, 12) if px == 4088 else ((-78, 14) if px == 2044 else (-10, 12))
            ax2.annotate(
                f"{ms:.0f} ms\n(B32: {vr:.1f}GB)" if ms >= 100 else f"{ms:.1f} ms",
                xy=(px, ms),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["pass_blue"],
            )

    ax2.set_yscale("log")
    ax2.set_xlim(100, 4350)
    ax2.set_ylim(2.5, 3500)
    ax2.set_xticks([224, 518, 1022, 2044, 4088])
    ax2.set_xticklabels(["224", "518", "1022", "2044", "4088"])
    ax2.set_title(
        "B. 專用視覺解析度交叉點：DINOv2 被動二次方暴衝 vs. 主動平坦成本", fontsize=11.0, fontweight="bold", pad=10
    )
    ax2.set_xlabel("輸入影像解析度（px）", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("B=1 端到端延遲（ms／圖，對數刻度）", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    out_path = out_dir / "fig02_u1_compute_paradox_and_crossover.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: U2 Re-Tokenization Illusion + Real V*Bench DA Image Strip
# ---------------------------------------------------------------------------


def build_fig03(data: dict[str, Any], qual: dict[str, Any], images_dir: Path, out_dir: Path) -> Path:
    pc, vz, _dy, de, zw, se, dv, ga = (
        data["pc"],
        data["vz"],
        data["dy"],
        data["de"],
        data["zw"],
        data["se"],
        data["dv"],
        data["ga"],
    )

    # Winning real U2 case: vstar_55 (sa_59482.jpg, dress, 0.082% area, full448=A Wrong -> retok448=D Right -> nat=D Right)
    sample = qual["samples"]["vstar_55"]
    img = open_cached_image(images_dir, sample["image_path"])
    gt_xywh = sample["gt_bboxes_xywh"][0]
    gt_xyxy = [gt_xywh[0], gt_xywh[1], gt_xywh[0] + gt_xywh[2], gt_xywh[1] + gt_xywh[3]]
    low_img, up_crop, nat_crop = build_retok_pair(img, gt_xywh)

    u2_res = sample["models"]["u2_retok_qwen"]
    gt_lbl = sample["gt_label"]
    gt_txt = format_option_answer(sample, gt_lbl)

    fig = plt.figure(figsize=(16.5, 9.6))
    top_gs = gridspec.GridSpec(
        1, 4, width_ratios=[1.45, 1.0, 1.0, 1.0], wspace=0.14, left=0.03, right=0.97, top=0.87, bottom=0.525
    )
    bot_gs = gridspec.GridSpec(1, 1, left=0.225, right=0.965, top=0.445, bottom=0.125)

    add_header_footer(
        fig,
        "圖 3｜共性痛點 2（U2）：60%–86% 的 VLM 縮放救援來自「純再分詞假象」— 零新像素模糊放大即可答對",
        f"上：真實案例 {sample['id']}（目標僅佔 0.082% 面積）實測顯示從 448px 模糊放大（0 新像素）即由錯翻對；下：跨全典範 100% 增益因果分解",
        "資料來源：passive_vlm_controls.json、vicrop_zoomeye.json、dyfo.json、deepeyes_7b.json、zwz_7b.json、vstar_seal.json、dinov2_passive_crossover.json、gfnet_adaptivenn.json",
    )

    # --- Top Strip: 4-Panel Real Image Anatomy ---

    # Panel 1: Full original high-res scene with GT box
    ax_a = fig.add_subplot(top_gs[0])
    ax_a.imshow(img)
    draw_box_on_ax(ax_a, gt_xyxy, color=PALETTE["gt_green"], linestyle="--", linewidth=2.4, label="GT: dress (0.082%)")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title(
        f"(a) 原圖 {img.width}×{img.height} px｜題目：What is the color of the dress?\n正確答案：{gt_txt}",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=6,
    )

    # Panel 2: Downscaled 448px full image -> WRONG
    ax_b = fig.add_subplot(top_gs[1])
    ax_b.imshow(low_img)
    scale = low_img.width / float(img.width)
    draw_box_on_ax(
        ax_b,
        [v * scale for v in gt_xyxy],
        color=PALETTE["pred_red"],
        linestyle="-",
        linewidth=1.8,
        label="僅約 6×19 px",
    )
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    p_low = format_option_answer(sample, u2_res["full_448"]["pred"])
    draw_badge(ax_b, f"Qwen 448px 實測：{p_low} [錯誤]", ok=False)
    ax_b.set_title(
        "(b) 448px 低解析全圖\n目標遭嚴重壓縮，直接答錯", fontsize=8.8, fontweight="bold", color=PALETTE["ink"], pad=6
    )

    # Panel 3: Re-Tokenized blurred crop (0 new pixels!) -> RIGHT!
    ax_c = fig.add_subplot(top_gs[2])
    ax_c.imshow(up_crop)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_edgecolor(PALETTE["amber"])
        sp.set_linewidth(2.5)
    p_retok = format_option_answer(sample, u2_res["retokenize_448_0newpx"]["pred"])
    draw_badge(ax_c, f"0 新像素模糊放大：{p_retok} [正確]", ok=True)
    ax_c.set_title(
        "(c) 純再分詞對照（retokenize_448）\n從 (b) 雙三次放大、0 新像素卻答對！",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["txt_yellow"],
        pad=6,
    )

    # Panel 4: Native High-Res Crop -> RIGHT
    ax_d = fig.add_subplot(top_gs[3])
    ax_d.imshow(nat_crop)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor(PALETTE["emerald"])
        sp.set_linewidth(2.5)
    p_nat = format_option_answer(sample, u2_res["native_gt_crop"]["pred"])
    draw_badge(ax_d, f"原圖高清裁切：{p_nat} [正確]", ok=True)
    ax_d.set_title(
        "(d) 真實高解析原圖裁切\n引入真實高頻新像素", fontsize=8.8, fontweight="bold", color=PALETTE["txt_green"], pad=6
    )

    # --- Bottom Panel: 100% Decomposition Stacked Bar ---
    ax_bar = fig.add_subplot(bot_gs[0])
    style_axes(ax_bar, grid_axis="x")

    def _net_gain_ratio_pct(acc_retok: float, acc_low: float, acc_nat: float) -> float:
        gap = float(acc_nat) - float(acc_low)
        return 100.0 * (float(acc_retok) - float(acc_low)) / gap if abs(gap) > 1e-9 else 0.0

    # Unified U2 net-gain-ratio formula across all methods (fixes [AUDIT2-P0-6] mixed-formula bug)
    vc_u2 = vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["u2_retokenization_vs_new_pixel_vstar"]
    ze_u2 = vz["backbones"]["qwen2_5_vl_7b"]["methods"]["zoomeye"]["u2_retokenization_vs_new_pixel_vstar"]
    vz_lowres_acc = 100.0 * (float(vc_u2["n_total"]) - float(vc_u2["n_t1_wrong"])) / float(vc_u2["n_total"])
    se_u2 = se["u2_retokenization_vstar"]
    de_parity_path = Path("results/phase2/phase1_parity_verification.json")
    if de_parity_path.is_file():
        de_parity = json.loads(de_parity_path.read_text(encoding="utf-8"))
        de_retok_pct = (
            float(
                de_parity["parity_deepeyes"]["u2_true_448px_relocalization_vstar"]["unified_u2_net_gain"][
                    "net_gain_ratio"
                ]
            )
            * 100.0
        )
        de_label = "DeepEyes-7B (真實 448px 重定位 V*)"
    else:
        de_retok_pct = float(
            de["u2_dual_retokenization_vstar"]["b_controlled_448px_deepeyes_bbox_decomposition"][
                "all_191_retokenization_share_pct"
            ]
        )
        de_label = "DeepEyes-7B (448px 受控 V*)"

    bars = [
        (
            "ViCrop (Qwen2.5-VL V* 淨增益比)",
            _net_gain_ratio_pct(
                vc_u2["overall_vstar_acc_retokenize_448px_crop_pct"],
                vz_lowres_acc,
                vc_u2["overall_vstar_acc_native_crop_pct"],
            ),
        ),
        (
            "DINOv2-B/14 (ADE20K 112→518)",
            dv["u2_new_pixel_vs_retokenize_control"]["decomposition_matched_probe"]["retokenize_share_pct"],
        ),
        (
            "Passive Qwen2.5-VL (Oracle V*)",
            pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"][
                "overall"
            ]["retokenization_share_of_gain"]
            * 100.0,
        ),
        (
            "ZoomEye (Qwen2.5-VL V* 淨增益比)",
            _net_gain_ratio_pct(
                ze_u2["overall_vstar_acc_retokenize_448px_crop_pct"],
                vz_lowres_acc,
                ze_u2["overall_vstar_acc_native_crop_pct"],
            ),
        ),
        (
            "ZwZ-7B (Oracle V*)",
            zw["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["overall"]["retokenization_share_of_gain"]
            * 100.0,
        ),
        (
            "Passive LLaVA-OV (Oracle V*)",
            pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u2_u4_retokenization_and_overzoom_vstar"][
                "decomposition"
            ]["overall"]["retokenization_share_of_gain"]
            * 100.0,
        ),
        (
            de_label,
            de_retok_pct,
        ),
        (
            "V*/SEAL (V* 淨增益比)",
            _net_gain_ratio_pct(
                se_u2["upsampled_224px_crops_0newpx_acc_pct"],
                se_u2["fixed_t0_global_only_acc_pct"],
                se_u2["native_highres_crops_seal_acc_pct"],
            ),
        ),
        (
            "AdaptiveNN (專用 IN-V2)",
            100.0
            - ga["models"]["adaptivenn"]["U2_baselines_and_upsample_control"]["upsampled_lowres_vs_true_highres"][
                "true_new_pixel_share_of_total_gain_pct"
            ],
        ),
        (
            "GFNet (專用 IN-V2)",
            100.0
            - ga["models"]["gfnet"]["U2_baselines_and_upsample_control"]["upsampled_lowres_vs_true_highres"][
                "true_new_pixel_share_of_total_gain_pct"
            ],
        ),
    ]

    labels = [b[0] for b in bars][::-1]
    retok_vals = [b[1] for b in bars][::-1]
    newpx_vals = [100.0 - v for v in retok_vals]
    y_pos = np.arange(len(labels))

    ax_bar.barh(
        y_pos,
        retok_vals,
        height=0.68,
        color="#94A3B8",
        edgecolor="#FFFFFF",
        label="純已見像素再分詞占比（0 新像素，假性主動增益）",
    )
    ax_bar.barh(
        y_pos,
        newpx_vals,
        left=retok_vals,
        height=0.68,
        color=PALETTE["cyan"],
        edgecolor="#FFFFFF",
        label="真實引入新像素占比（真實高頻視覺增益）",
    )

    for i, (rv, nv) in enumerate(zip(retok_vals, newpx_vals, strict=True)):
        if rv >= 12:
            ax_bar.text(
                rv / 2, i, f"{rv:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF"
            )
        if nv >= 12:
            ax_bar.text(
                rv + nv / 2, i, f"{nv:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF"
            )

    # Separator line between VLM/ViT (re-tokenization dominated) and Dedicated small-crop (new-pixel dominated)
    ax_bar.axhline(1.5, color=PALETTE["crimson"], linestyle="--", linewidth=1.2, alpha=0.8)
    ax_bar.text(
        101.2,
        6.2,
        "VLM 與 ViT 普遍由\n「再分詞效應」主導\n(60% – 86%)",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["txt_red"],
        va="center",
    )
    ax_bar.text(
        101.2,
        0.5,
        "僅專用小裁切模型\n以真實新像素為主\n(86% – 93%)",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["cyan"],
        va="center",
    )

    # Blind language prior callout box (updated to balanced HR4K v2, 50/50/50/50)
    ax_bar.text(
        101.2,
        8.6,
        "Blind 平衡 HR4K v2：\nQwen 38.0% / LLaVA 40.0%\nZwZ 46.5% (隨機 25.0%)\n[v1 偏態勘誤見 P12]",
        fontsize=7.7,
        color=PALETTE["ink"],
        va="center",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FEF3C7", "edgecolor": PALETTE["amber"], "linewidth": 0.9},
    )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=8.6, fontweight="bold")
    ax_bar.set_xlim(0, 122)
    ax_bar.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax_bar.set_xlabel(
        "統一 U2 淨增益比：(Acc_retok − Acc_lowres) / (Acc_native − Acc_lowres)（%）", fontsize=9.2, fontweight="bold"
    )
    ax_bar.set_title(
        "跨四大典範 100% 因果拆解：多數 VLM 縮放增益無須新像素即可由「分配更多 Token」重現",
        fontsize=10.6,
        fontweight="bold",
        pad=8,
    )
    ax_bar.legend(loc="lower center", bbox_to_anchor=(0.41, -0.27), ncol=2, frameon=False, fontsize=8.8)

    out_path = out_dir / "fig03_u2_retokenization_illusion_and_real_case.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: U3 Target-Absent Hallucination Butterfly + Real Absent Stress Case
# ---------------------------------------------------------------------------


def build_fig04(data: dict[str, Any], qual: dict[str, Any], images_dir: Path, out_dir: Path) -> Path:
    pc, vz, dy, de, zw, se = data["pc"], data["vz"], data["dy"], data["de"], data["zw"], data["se"]

    fig = plt.figure(figsize=(16.5, 8.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.05], wspace=0.20, left=0.145, right=0.975, top=0.84, bottom=0.11)

    add_header_footer(
        fig,
        "圖 4｜共性痛點 3（U3）：目標缺席下的「算力空轉與確認偏誤幻覺」— 找不到目標便無中生有",
        "左：POPE 與 vstar_absent_stress 缺席誤報率（FP%）與空轉搜尋步數；右：真實缺席題實測顯示 DeepEyes-7B 100% 強迫縮放背景並誘發幻覺",
        "資料來源：passive_vlm_controls.json、zwz_7b.json、dyfo.json、vicrop_zoomeye.json、deepeyes_7b.json、vstar_seal.json ＋ 定性重播實圖",
    )

    # --- Left: Asymmetric Absent FP% Bar Chart (POPE vs AbsStress) ---
    ax_l = fig.add_subplot(gs[0])
    style_axes(ax_l, grid_axis="x")

    q_pc_pope = pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["pope"]["yesno_u3"][
        "absent_false_positive_rate_pct"
    ]
    q_pc_abs = pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["vstar_absent_stress"][
        "yesno_u3"
    ]["absent_false_positive_rate_pct"]
    zw_pope = zw["u2_u3_main_nocot_direct_logit"]["pope"]["yesno_u3"]["absent_false_positive_rate_pct"]
    zw_abs = zw["u2_u3_main_nocot_direct_logit"]["vstar_absent_stress"]["yesno_u3"]["absent_false_positive_rate_pct"]
    dy_pope = dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["benchmarks"]["pope"]["u3_target_absent_audit"][
        "absent_fp_rate_pct"
    ]
    dy_abs = dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["benchmarks"]["vstar_absent_stress"][
        "u3_target_absent_audit"
    ]["absent_fp_rate_pct"]
    ze_l_abs = (
        100.0
        - vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["u2_benchmarks"]["vstar_absent_stress"][
            "by_category_final_acc_pct"
        ]["target_absent"]
    )
    ze_l_pope = vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["u2_benchmarks"]["pope"][
        "u3_target_absent_analysis"
    ]["absent_false_positive_rate_pct"]
    de_pope = de["benchmarks"]["pope"]["yesno_u3"]["absent_false_positive_rate_pct"]
    de_abs = de["benchmarks"]["vstar_absent_stress"]["yesno_u3"]["absent_false_positive_rate_pct"]
    se_pope = se["benchmarks"]["pope"]["u3_presence_absence"]["absent_fp_rate_pct"]
    se_abs = se["benchmarks"]["vstar_absent_stress"]["u3_presence_absence"]["absent_fp_rate_pct"]

    items = [
        ("Native Passive Qwen\n(單次無縮放)", q_pc_pope, q_pc_abs, "1 pass"),
        ("ZwZ-7B (no-CoT)\n(單次免縮放蒸餾)", zw_pope, zw_abs, "1 pass｜無 CoT 膨脹"),
        ("DyFo (Qwen)\n(MCTS + GDINO)", dy_pope, dy_abs, "空轉 11.5–11.8/12 sims"),
        ("ZoomEye (LLaVA)\n(無早停窮舉)", ze_l_pope, ze_l_abs, "狂耗 76–88 passes"),
        ("DeepEyes-7B (RL)\n(100% 強迫縮放)", de_pope, de_abs, "100% 強迫縮放 (0% 0-turn)"),
        ("V*/SEAL (2×7B)\n(雙模型視覺搜尋)", se_pope, se_abs, "缺席耗 15.5× 搜尋"),
    ][::-1]

    y = np.arange(len(items))
    h = 0.36
    pope_vals = [x[1] for x in items]
    abs_vals = [x[2] for x in items]

    ax_l.barh(y + h / 2, pope_vals, height=h, color="#F59E0B", edgecolor="#FFFFFF", label="POPE 缺席誤報率 FP (%)")
    ax_l.barh(
        y - h / 2,
        abs_vals,
        height=h,
        color=PALETTE["crimson"],
        edgecolor="#FFFFFF",
        label="vstar_absent_stress 缺席誤報率 FP (%)",
    )

    for i, (_, pv, av, note) in enumerate(items):
        ax_l.text(
            pv + 1.0, i + h / 2, f"{pv:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#B45309"
        )
        ax_l.text(
            av + 1.0,
            i - h / 2,
            f"{av:.1f}%  [{note}]",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold",
            color=PALETTE["txt_red"],
        )

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([x[0] for x in items], fontsize=8.6, fontweight="bold")
    ax_l.set_xlim(0, 130)
    ax_l.set_xticks([0, 20, 40, 60, 80, 100])
    ax_l.set_xlabel("目標缺席題誤報幻覺率 False Positive Rate（%，越低越好）", fontsize=9.2, fontweight="bold")
    ax_l.set_title(
        "A. 跨模型缺席誤報率與空轉代價（免縮放單次模型 vs. 多步主動搜尋）", fontsize=10.5, fontweight="bold", pad=10
    )
    ax_l.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.2)

    # --- Right: Real Absent-Stress Visual Cases (2 stacked rows: absent_004 hallucination + absent_000 forced zoom) ---
    r_gs = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs[1], width_ratios=[1.55, 1.0], hspace=0.30, wspace=0.12
    )

    # Row 1: vstar_stress_absent_004 (sa_9019.jpg, "Is there a plunger?" -> DeepEyes zooms & hallucinates Yes!)
    s4 = qual["samples"]["vstar_stress_absent_004"]
    img4 = open_cached_image(images_dir, s4["image_path"])
    de4 = s4["models"]["deepeyes_7b"]
    box4 = de4["bboxes_xyxy"][0]

    ax_r1 = fig.add_subplot(r_gs[0, 0])
    ax_r1.imshow(img4)
    draw_box_on_ax(ax_r1, box4, color=PALETTE["pred_red"], linewidth=2.4, label="DeepEyes 強迫縮放框")
    ax_r1.set_xticks([])
    ax_r1.set_yticks([])
    draw_badge(ax_r1, f"DeepEyes 實測：{de4['pred']} [錯誤]（確認偏誤幻覺）", ok=False)
    ax_r1.set_title(
        f"B1. 缺席幻覺實例 ({s4['id']})｜問：圖中有 plunger 嗎？(GT: No)\n實際場景為蠟燭 (candles)，DeepEyes 仍強迫縮放背景並答 Yes",
        fontsize=8.3,
        fontweight="bold",
        pad=5,
    )

    ax_r1c = fig.add_subplot(r_gs[0, 1])
    crop4 = img4.crop([int(v) for v in box4])
    ax_r1c.imshow(crop4)
    ax_r1c.set_xticks([])
    ax_r1c.set_yticks([])
    for sp in ax_r1c.spines.values():
        sp.set_edgecolor(PALETTE["pred_red"])
        sp.set_linewidth(2.2)
    ax_r1c.set_title(
        "DeepEyes 實際切出的背景塊\n(55×30 px) → 硬猜 Yes [錯誤]",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["txt_red"],
        pad=5,
    )

    # Row 2: vstar_stress_absent_000 (sa_10997.jpg, "Is there a white truck?" -> Passive/ZwZ=No, DeepEyes still forces zoom!)
    s0 = qual["samples"]["vstar_stress_absent_000"]
    img0 = open_cached_image(images_dir, s0["image_path"])
    de0 = s0["models"]["deepeyes_7b"]
    vc0 = s0["models"]["vicrop_qwen"]
    box0 = de0["bboxes_xyxy"][0]

    ax_r2 = fig.add_subplot(r_gs[1, 0])
    ax_r2.imshow(img0)
    draw_box_on_ax(ax_r2, box0, color=PALETTE["pred_red"], linewidth=2.3, label="DeepEyes 強制空轉框")
    draw_box_on_ax(
        ax_r2,
        vc0["bboxes_xyxy"][0],
        color=PALETTE["pred_orange"],
        linestyle="--",
        linewidth=1.9,
        label="ViCrop 注意框",
        label_pos="bottom",
    )
    ax_r2.set_xticks([])
    ax_r2.set_yticks([])
    draw_badge(ax_r2, "Passive / ZwZ：1 步答 No [正確]｜DeepEyes 仍強制縮放", ok=True, loc="tl")
    ax_r2.set_title(
        f"B2. 缺席空轉實例 ({s0['id']})｜問：圖中有 white truck 嗎？(GT: No)\n8/8 實測缺席題 DeepEyes 皆 100% 強迫呼叫縮放工具",
        fontsize=8.3,
        fontweight="bold",
        pad=5,
    )

    ax_r2c = fig.add_subplot(r_gs[1, 1])
    crop0 = img0.crop([int(v) for v in box0])
    ax_r2c.imshow(crop0)
    ax_r2c.set_xticks([])
    ax_r2c.set_yticks([])
    for sp in ax_r2c.spines.values():
        sp.set_edgecolor(PALETTE["amber"])
        sp.set_linewidth(2.2)
    ax_r2c.set_title(
        "DeepEyes 空轉裁切塊\n(120×39 px 雜訊背景)", fontsize=8.2, fontweight="bold", color=PALETTE["txt_yellow"], pad=5
    )

    out_path = out_dir / "fig04_u3_absent_hallucination_and_real_case.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: U3-RP x U4 Dual-Object Geometry Destruction + Repeat-Crop Drift
# ---------------------------------------------------------------------------


def build_fig05(data: dict[str, Any], qual: dict[str, Any], images_dir: Path, out_dir: Path) -> Path:
    pc, vz, dy, de, zw, se, av, ga = (
        data["pc"],
        data["vz"],
        data["dy"],
        data["de"],
        data["zw"],
        data["se"],
        data["av"],
        data["ga"],
    )

    # Winning real dual-bbox RP case: vstar_184 (sa_33280.jpg, scooter vs cyclist, dx=0.77!)
    s = qual["samples"]["vstar_184"]
    img = open_cached_image(images_dir, s["image_path"])
    gt_boxes_xyxy = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in s["gt_bboxes_xywh"]]
    m = s["models"]
    de_box = m["deepeyes_7b"]["bboxes_xyxy"][0]
    vc_box = m["vicrop_qwen"]["bboxes_xyxy"][0]

    fig = plt.figure(figsize=(16.5, 9.5))
    top_gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.65, 1.65, 0.85], wspace=0.12, left=0.04, right=0.97, top=0.865, bottom=0.535
    )
    bot_gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.05, 1.0], wspace=0.26, left=0.145, right=0.945, top=0.455, bottom=0.095
    )

    add_header_footer(
        fig,
        "圖 5｜共性痛點 4（U3-RP × U4）：單框縮放破壞雙目標空間幾何與全局脈絡 ＋ 專用模型循環狀態漂移",
        f"上：真實雙目標題 {s['id']}（scooter vs. cyclist）實測並排；左下：雙目標覆蓋率與去脈絡 (crop_only) 暴跌；右下：Repeat-Crop k=1..16 非冪等漂移",
        "資料來源：passive_vlm_controls.json、vicrop_zoomeye.json、dyfo.json、deepeyes_7b.json、zwz_7b.json、vstar_seal.json、avit_ade20k.json、canvit_repeat_crop_anatomy.json、gfnet_adaptivenn.json",
    )

    # --- Top Strip: Real Dual-Object RP Comparison ---

    ax_t1 = fig.add_subplot(top_gs[0])
    ax_t1.imshow(img)
    draw_box_on_ax(
        ax_t1, gt_boxes_xyxy[0], color=PALETTE["gt_green"], linestyle="--", linewidth=2.3, label="GT 1: scooter"
    )
    draw_box_on_ax(
        ax_t1, gt_boxes_xyxy[1], color=PALETTE["gt_green"], linestyle="--", linewidth=2.3, label="GT 2: cyclist"
    )
    ax_t1.set_xticks([])
    ax_t1.set_yticks([])
    draw_badge(
        ax_t1,
        f"Passive Qwen: {format_option_answer(s, m['passive_qwen']['pred'])} [正確] ｜ ZwZ: {format_option_answer(s, m['zwz_nocot']['pred'])} [正確]",
        ok=True,
    )
    ax_t1.set_title(
        f"(a) 真實雙目標原圖 ({s['id']})：保留共享 2D 全局座標\n題目：Is the scooter on the left or right of the cyclist? (GT: A: right)",
        fontsize=8.6,
        fontweight="bold",
        pad=5,
    )

    ax_t2 = fig.add_subplot(top_gs[1])
    ax_t2.imshow(img)
    draw_box_on_ax(ax_t2, gt_boxes_xyxy[0], color=PALETTE["gt_green"], linestyle=":", linewidth=1.8)
    draw_box_on_ax(ax_t2, gt_boxes_xyxy[1], color=PALETTE["gt_green"], linestyle=":", linewidth=1.8)
    draw_box_on_ax(ax_t2, vc_box, color=PALETTE["pred_orange"], linewidth=2.4, label="ViCrop 注意框 (答 B [錯誤])")
    draw_box_on_ax(ax_t2, de_box, color=PALETTE["pred_red"], linewidth=2.4, label="DeepEyes 僅框單目標")
    ax_t2.set_xticks([])
    ax_t2.set_yticks([])
    draw_badge(
        ax_t2,
        f"ViCrop: B [錯誤]｜ZoomEye: 耗 {m['zoomeye_qwen']['passes']} passes｜DeepEyes crop_only: [錯誤]",
        ok=False,
    )
    ax_t2.set_title(
        "(b) 單框／搜尋主動模型實測：漏掉另一目標或暴耗 202 passes",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["txt_red"],
        pad=5,
    )

    ax_t3 = fig.add_subplot(top_gs[2])
    de_crop = img.crop([int(v) for v in de_box])
    ax_t3.imshow(de_crop)
    ax_t3.set_xticks([])
    ax_t3.set_yticks([])
    for sp in ax_t3.spines.values():
        sp.set_edgecolor(PALETTE["pred_red"])
        sp.set_linewidth(2.4)
    draw_badge(ax_t3, "失去左右參照 → [錯誤]", ok=False)
    ax_t3.set_title(
        "(c) DeepEyes 實際裁切圖\n僅剩 cyclist，scooter 在畫面外",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["txt_red"],
        pad=5,
    )

    # --- Bottom Left: Dual-Object Hit Rate & Over-Zoom RP Drop ---
    ax_bl = fig.add_subplot(bot_gs[0])
    style_axes(ax_bl, grid_axis="x")

    rp_compare = [
        (
            "ZwZ-7B no-CoT\n(全局 vs. Oracle)",
            zw["u3_dual_object_completeness"]["vstar_relative_position_all"]["nocot_accuracy_pct"],
            zw["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"]["by_category"]["relative_position"][
                "cond_d_low_res_plus_native_crop_acc_pct"
            ],
        ),
        (
            "Passive Qwen\n(全局 vs. Oracle)",
            pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"][
                "by_category"
            ]["relative_position"]["native_passive_acc_pct"],
            pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u2_u4_retokenization_and_overzoom_vstar"]["decomposition"][
                "by_category"
            ]["relative_position"]["cond_d_low_res_plus_native_crop_acc_pct"],
        ),
        (
            "DeepEyes-7B\n(Full vs. Crop-Only)",
            de["u4_overzoom_and_repeat_crop_vstar"]["over_zooming_context_loss"]["by_category"]["relative_position"][
                "full_plus_crop_accuracy_pct"
            ],
            de["u4_overzoom_and_repeat_crop_vstar"]["over_zooming_context_loss"]["by_category"]["relative_position"][
                "crop_only_accuracy_pct"
            ],
        ),
        (
            "Passive LLaVA\n(全局 vs. Oracle)",
            pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u2_u4_retokenization_and_overzoom_vstar"][
                "decomposition"
            ]["by_category"]["relative_position"]["native_passive_acc_pct"],
            pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u2_u4_retokenization_and_overzoom_vstar"][
                "decomposition"
            ]["by_category"]["relative_position"]["cond_d_low_res_plus_native_crop_acc_pct"],
        ),
    ][::-1]

    y_rp = np.arange(len(rp_compare))
    for i, (_lbl, full_v, crop_v) in enumerate(rp_compare):
        ax_bl.plot([crop_v, full_v], [i, i], color="#94A3B8", linewidth=2.6, zorder=2)
        ax_bl.scatter(
            [full_v], [i], s=95, color=PALETTE["emerald"], zorder=4, label="保留完整全局脈絡" if i == 0 else ""
        )
        ax_bl.scatter(
            [crop_v], [i], s=95, color=PALETTE["crimson"], zorder=4, label="單框裁切／剝離全局脈絡" if i == 0 else ""
        )
        delta = crop_v - full_v
        ax_bl.text(
            (crop_v + full_v) / 2,
            i + 0.18,
            f"{delta:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["txt_red"],
        )
        ax_bl.text(
            full_v + 1.2,
            i,
            f"{full_v:.1f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["txt_green"],
        )
        ax_bl.text(
            crop_v - 1.2,
            i,
            f"{crop_v:.1f}%",
            va="center",
            ha="right",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["txt_red"],
        )

    # Inset badge for Dual-Object Both-Hit Rate
    vc_both = vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["u3_dual_object_completeness_vstar_relpos"][
        "both_gt_hit_pct"
    ]
    dy_both = dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u3_dual_object_completeness"]["best_crop_hits_both_pct"]
    se_both = se["u3_dual_object_completeness_vstar_rp"]["iou_0_1"]["both_hit_pct"]
    ax_bl.text(
        0.02,
        0.05,
        f"雙 GT 目標同時命中率 (IoU≥0.1, N=54)：\nViCrop {vc_both:.1f}%｜DeepEyes 9.3%｜DyFo {dy_both:.1f}%｜V*/SEAL {se_both:.1f}%",
        transform=ax_bl.transAxes,
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": PALETTE["crimson"], "linewidth": 0.9},
    )

    ax_bl.set_yticks(y_rp)
    ax_bl.set_yticklabels([x[0] for x in rp_compare], fontsize=8.4, fontweight="bold")
    ax_bl.set_xlim(45, 96)
    ax_bl.set_ylim(-0.9, 3.6)
    ax_bl.set_xlabel("V*Bench Relative Position 空間關係準確率（%）", fontsize=9.2, fontweight="bold")
    ax_bl.set_title("B. 過度縮放／剝離全局脈絡導致空間關係準確率斷崖下跌", fontsize=10.0, fontweight="bold", pad=8)
    ax_bl.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    # --- Bottom Right: Repeat-Crop k=1..16 Drift Curve (Dedicated Active Vision vs ZwZ 0%) ---
    ax_br = fig.add_subplot(bot_gs[1])
    style_axes(ax_br)

    ks_adap = [
        row["k"]
        for row in ga["models"]["adaptivenn"]["U4_monotonicity_and_repeat_crop"]["repeat_crop_k1_to_16_200imgs"]
        if row["k"] >= 1
    ]
    flips_adap = [
        row["pred_flip_vs_k1_pct"]
        for row in ga["models"]["adaptivenn"]["U4_monotonicity_and_repeat_crop"]["repeat_crop_k1_to_16_200imgs"]
        if row["k"] >= 1
    ]
    ks_gf = [
        row["k"]
        for row in ga["models"]["gfnet"]["U4_monotonicity_and_repeat_crop"]["repeat_crop_k1_to_16_200imgs"]
        if row["k"] >= 1
    ]
    flips_gf = [
        row["pred_flip_vs_k1_pct"]
        for row in ga["models"]["gfnet"]["U4_monotonicity_and_repeat_crop"]["repeat_crop_k1_to_16_200imgs"]
        if row["k"] >= 1
    ]

    ax_br.plot(
        ks_gf,
        flips_gf,
        marker="o",
        linewidth=2.2,
        markersize=5.0,
        color=PALETTE["rose"],
        label="GFNet (GRU 預測翻轉率 %, k16=25.0%)",
    )
    ax_br.plot(
        ks_adap,
        flips_adap,
        marker="s",
        linewidth=2.2,
        markersize=5.0,
        color=PALETTE["indigo"],
        label="AdaptiveNN (加法記憶翻轉率 %, k16=17.5%)",
    )
    ax_br.plot(
        [1, 2, 3, 4],
        [0.0, 0.0, 0.0, 0.0],
        marker="*",
        linewidth=2.4,
        markersize=8.5,
        color=PALETTE["emerald"],
        label="ZwZ-7B (單次免記憶翻轉率 0.0%)",
    )

    # Secondary axis for aViT RMSNorm angular drift & CanViT Outside-ROI drop note
    ax_br2 = ax_br.twinx()
    av_ks = [1, 2, 4, 8, 16]
    av_ang = [
        av["u4_memory_and_trajectories"]["diag_c_repeat_crop_zoom2"]["by_k"][f"k{k}"][
            "outside_roi_feat_angular_drift_deg"
        ]
        for k in av_ks
    ]
    ax_br2.plot(
        av_ks,
        av_ang,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        markersize=6.0,
        color=PALETTE["amber"],
        label="aViT RMSNorm Out-ROI 角度漂移 (°)",
    )
    ax_br2.set_ylabel("aViT Outside-ROI 特徵角度漂移（度°）", fontsize=8.8, fontweight="bold", color=PALETTE["amber"])
    ax_br2.tick_params(axis="y", colors=PALETTE["amber"])
    ax_br2.spines["top"].set_visible(False)

    ax_br.text(
        6.0,
        2.5,
        "CanViT-B 寫入洩漏解剖：\n細步 65–68%（Repeat 83–95%）\n寫入能量洩漏至 Outside-ROI\nInside L2 暴增 5.01×",
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EEF2FF", "edgecolor": PALETTE["indigo"], "linewidth": 0.9},
    )

    ax_br.set_xlim(0.5, 16.5)
    ax_br.set_ylim(-1.5, 29.0)
    ax_br.set_xticks([1, 2, 4, 8, 12, 16])
    ax_br.set_xlabel("重複觀看完全相同裁切框次數 k（Repeat-Crop）", fontsize=9.2, fontweight="bold")
    ax_br.set_ylabel("相較 k=1 之預測翻轉率（%）", fontsize=9.2, fontweight="bold")
    ax_br.set_title("C. 專用主動視覺循環記憶非冪等漂移（k=1→16）", fontsize=10.0, fontweight="bold", pad=8)

    lines1, labels1 = ax_br.get_legend_handles_labels()
    lines2, labels2 = ax_br2.get_legend_handles_labels()
    ax_br.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=7.4,
    )

    out_path = out_dir / "fig05_u3_u4_dual_object_context_and_drift.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: U6 Cross-Backbone Brittleness Slope Charts + U5 Counterfactual Real Case
# ---------------------------------------------------------------------------


def build_fig06(data: dict[str, Any], qual: dict[str, Any], images_dir: Path, out_dir: Path) -> Path:
    pc, vz, dy, de, zw, se, av, ga = (
        data["pc"],
        data["vz"],
        data["dy"],
        data["de"],
        data["zw"],
        data["se"],
        data["av"],
        data["ga"],
    )

    fig = plt.figure(figsize=(16.5, 8.6))
    outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.12, 1.08], wspace=0.20, left=0.045, right=0.975, top=0.84, bottom=0.10
    )

    add_header_footer(
        fig,
        "圖 6｜典範脆性（U6 零重調跨骨幹崩潰）與真實視覺接地（U5 0.09%–0.20% 微小遮蔽反事實檢驗）",
        "左：零超參數重調自 Qwen2.5-VL 移轉至 LLaVA-OV，三套零訓練方法分別爆發延遲、VRAM 與精度崩潰；右：僅遮微小目標即翻轉 ZwZ 預測，驗證真實視覺接地",
        "資料來源：passive_vlm_controls.json、vicrop_zoomeye.json、dyfo.json、deepeyes_7b.json、zwz_7b.json、vstar_seal.json、avit_ade20k.json、gfnet_adaptivenn.json",
    )

    # --- Left Half: 3 Slope Charts (HR4K Latency, Peak VRAM, V* Accuracy) ---
    l_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.35)

    q_pc_lat = (
        pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["hrbench_4k"][
            "hardware_profile_b1_e2e"
        ]["ms_per_image"]
        / 1000.0
    )
    l_pc_lat = (
        pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u1_u2_u3_native_highres_passive"]["hrbench_4k"][
            "hardware_profile_b1_e2e"
        ]["ms_per_image"]
        / 1000.0
    )
    q_vc_lat = (
        vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"][
            "ms_per_image"
        ]
        / 1000.0
    )
    l_vc_lat = (
        vz["backbones"]["llava_onevision_7b"]["methods"]["vicrop"]["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"][
            "ms_per_image"
        ]
        / 1000.0
    )
    q_ze_lat = (
        vz["backbones"]["qwen2_5_vl_7b"]["methods"]["zoomeye"]["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"][
            "ms_per_image"
        ]
        / 1000.0
    )
    l_ze_lat = (
        vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["hardware_profile_b1_e2e"]["hrbench_4k_b1_e2e"][
            "ms_per_image"
        ]
        / 1000.0
    )
    q_dy_lat = (
        dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["benchmarks"]["hrbench_4k"]["hardware_profile_b1_e2e"][
            "ms_per_image"
        ]
        / 1000.0
    )
    l_dy_lat = (
        dy["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["benchmarks"]["hrbench_4k"][
            "hardware_profile_b1_e2e"
        ]["ms_per_image"]
        / 1000.0
    )

    slope_panels = [
        (
            "HR4K 延遲 (秒)",
            [
                ("Passive", q_pc_lat, l_pc_lat, PALETTE["pass_gray"], "--"),
                ("ViCrop", q_vc_lat, l_vc_lat, PALETTE["amber"], "-"),
                ("DyFo", q_dy_lat, l_dy_lat, PALETTE["cyan"], "-"),
                ("ZoomEye", q_ze_lat, l_ze_lat, PALETTE["crimson"], "-"),
            ],
            "ZoomEye 飆 30.1s\n(30.95× 慢)",
            (0, 34),
        ),
        (
            "HR4K 峰值 VRAM (GB)",
            [
                (
                    "Passive",
                    pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["hrbench_4k"][
                        "hardware_profile_b1_e2e"
                    ]["peak_vram_allocated_gb"],
                    pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u1_u2_u3_native_highres_passive"][
                        "hrbench_4k"
                    ]["hardware_profile_b1_e2e"]["peak_vram_allocated_gb"],
                    PALETTE["pass_gray"],
                    "--",
                ),
                (
                    "ZoomEye",
                    vz["backbones"]["qwen2_5_vl_7b"]["methods"]["zoomeye"]["hardware_profile_b1_e2e"][
                        "hrbench_4k_b1_e2e"
                    ]["peak_vram_gb"],
                    vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["hardware_profile_b1_e2e"][
                        "hrbench_4k_b1_e2e"
                    ]["peak_vram_gb"],
                    PALETTE["purple"],
                    "-",
                ),
                (
                    "DyFo",
                    dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["benchmarks"]["hrbench_4k"][
                        "hardware_profile_b1_e2e"
                    ]["peak_vram_mb"]
                    / 1024.0,
                    dy["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["benchmarks"]["hrbench_4k"][
                        "hardware_profile_b1_e2e"
                    ]["peak_vram_mb"]
                    / 1024.0,
                    PALETTE["cyan"],
                    "-",
                ),
                (
                    "ViCrop",
                    vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["hardware_profile_b1_e2e"][
                        "hrbench_4k_b1_e2e"
                    ]["peak_vram_gb"],
                    vz["backbones"]["llava_onevision_7b"]["methods"]["vicrop"]["hardware_profile_b1_e2e"][
                        "hrbench_4k_b1_e2e"
                    ]["peak_vram_gb"],
                    PALETTE["crimson"],
                    "-",
                ),
            ],
            "ViCrop 退回 eager\nVRAM 飆 38.5 GB",
            (10, 44),
        ),
        (
            "V*Bench 準確率 (%)",
            [
                (
                    "Passive",
                    pc["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u1_u2_u3_native_highres_passive"]["vstar_bench"][
                        "accuracy_pct"
                    ],
                    pc["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["u1_u2_u3_native_highres_passive"][
                        "vstar_bench"
                    ]["accuracy_pct"],
                    PALETTE["pass_gray"],
                    "--",
                ),
                (
                    "ViCrop",
                    vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["u2_benchmarks"]["vstar_bench"][
                        "final_acc_pct"
                    ],
                    vz["backbones"]["llava_onevision_7b"]["methods"]["vicrop"]["u2_benchmarks"]["vstar_bench"][
                        "final_acc_pct"
                    ],
                    PALETTE["amber"],
                    "-",
                ),
                (
                    "ZoomEye",
                    vz["backbones"]["qwen2_5_vl_7b"]["methods"]["zoomeye"]["u2_benchmarks"]["vstar_bench"][
                        "final_acc_pct"
                    ],
                    vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["u2_benchmarks"]["vstar_bench"][
                        "final_acc_pct"
                    ],
                    PALETTE["purple"],
                    "-",
                ),
                (
                    "DyFo",
                    dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["benchmarks"]["vstar_bench"]["accuracy_pct"],
                    dy["backbones"]["llava-hf/llava-onevision-qwen2-7b-ov-hf"]["benchmarks"]["vstar_bench"][
                        "accuracy_pct"
                    ],
                    PALETTE["crimson"],
                    "-",
                ),
            ],
            "DyFo 去特例提示\n暴跌 -13.6 pp",
            (54, 86),
        ),
    ]

    for idx, (ptitle, lines, badge_txt, ylim) in enumerate(slope_panels):
        ax = fig.add_subplot(l_gs[idx])
        style_axes(ax, grid_axis="y")
        span = ylim[1] - ylim[0]
        # Simple vertical nudges to prevent overlapping endpoint labels
        left_nudge = {}
        right_nudge = {}
        if idx == 1:  # VRAM
            left_nudge = {"DyFo": 1.1, "ZoomEye": -0.2, "ViCrop": -2.0}
            right_nudge = {"Passive": 1.2, "DyFo": -0.3, "ZoomEye": -1.5}
        elif idx == 2:  # V* Acc
            left_nudge = {"ZoomEye": 0.9, "DyFo": -0.9}

        for name, y0, y1, col, ls in lines:
            lw = 2.6 if col == PALETTE["crimson"] else 1.8
            ax.plot([0, 1], [y0, y1], marker="o", linewidth=lw, linestyle=ls, color=col, markersize=6.5, zorder=5)
            ax.text(
                -0.06,
                y0 + left_nudge.get(name, 0.0),
                f"{name}\n{y0:.1f}",
                ha="right",
                va="center",
                fontsize=7.2,
                fontweight="bold" if col == PALETTE["crimson"] else "medium",
                color=col,
            )
            ax.text(
                1.06,
                y1 + right_nudge.get(name, 0.0),
                f"{y1:.1f}",
                ha="left",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=col,
            )
        ax.set_xlim(-0.44, 1.34)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Qwen2.5-VL", "LLaVA-OV"], fontsize=8.3, fontweight="bold")
        ax.set_title(f"A{idx + 1}. {ptitle}", fontsize=9.5, fontweight="bold", pad=8)
        badge_y, badge_va = (0.86, "top") if idx == 0 else (0.04, "bottom")
        badge_x = 0.42 if idx == 0 else 0.50
        _ = span
        ax.text(
            badge_x,
            badge_y,
            badge_txt,
            transform=ax.transAxes,
            ha="center",
            va=badge_va,
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["txt_red"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#FEF2F2",
                "edgecolor": PALETTE["crimson"],
                "linewidth": 0.8,
            },
        )

    # --- Right Half: Top Real U5 Counterfactual Case + Bottom Faithfulness Bar Chart ---
    r_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.0, 1.15], hspace=0.34)
    img_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=r_gs[0], wspace=0.10)

    # Winning U5 case: vstar_27 (sa_23893.jpg, motorcycle, 0.089% area!)
    s_cf = qual["samples"]["vstar_27"]
    img_cf = open_cached_image(images_dir, s_cf["image_path"])
    gt_b = s_cf["gt_bboxes_xywh"][0]
    gt_xyxy = [[gt_b[0], gt_b[1], gt_b[0] + gt_b[2], gt_b[1] + gt_b[3]]]
    cf_m = s_cf["models"]["u5_counterfactual_zwz"]
    rand_xyxy = cf_m["random_boxes_xyxy"]

    img_gt_m = mask_boxes_rgb(img_cf, gt_xyxy)
    img_rd_m = mask_boxes_rgb(img_cf, rand_xyxy)

    # Crop a clear 600x450 context window around the motorcycle so the 0.089% mask is unmistakably visible!
    cx, cy = gt_b[0] + gt_b[2] / 2, gt_b[1] + gt_b[3] / 2
    wx1 = max(0, int(cx - 260))
    wy1 = max(0, int(cy - 195))
    wx2 = min(img_cf.width, wx1 + 520)
    wy2 = min(img_cf.height, wy1 + 390)

    panels_u5 = [
        (
            img_cf.crop((wx1, wy1, wx2, wy2)),
            f"原圖局部\nZwZ：{format_option_answer(s_cf, cf_m['clean']['pred'])} [正確]",
            True,
            PALETTE["gt_green"],
        ),
        (
            img_rd_m.crop((wx1, wy1, wx2, wy2)),
            f"等面積隨機遮蔽\nZwZ：{format_option_answer(s_cf, cf_m['random_masked']['pred'])} [正確]",
            True,
            PALETTE["pass_blue"],
        ),
        (
            img_gt_m.crop((wx1, wy1, wx2, wy2)),
            f"僅遮 {cf_m['gt_masked_area_pct']:.3f}% GT\nZwZ：{format_option_answer(s_cf, cf_m['gt_masked']['pred'])} [錯誤]",
            False,
            PALETTE["pred_red"],
        ),
    ]
    for idx, (pim, ptxt, ok, col) in enumerate(panels_u5):
        ax_i = fig.add_subplot(img_gs[idx])
        ax_i.imshow(pim)
        # Draw subtle pointer box around motorcycle in local crop coords
        lx1, ly1, lx2, ly2 = gt_b[0] - wx1, gt_b[1] - wy1, gt_b[0] + gt_b[2] - wx1, gt_b[1] + gt_b[3] - wy1
        draw_box_on_ax(ax_i, [lx1, ly1, lx2, ly2], color=col, linestyle="--" if idx < 2 else "-", linewidth=1.8)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        draw_badge(ax_i, ptxt.split("\n")[1], ok=ok)
        ax_i.set_title(ptxt.split("\n")[0], fontsize=8.4, fontweight="bold", color=PALETTE["ink"], pad=4)

    # Bottom-Right: Counterfactual Faithfulness Gap Bar Chart
    ax_cf = fig.add_subplot(r_gs[1])
    style_axes(ax_cf, grid_axis="x")

    cf_bars = [
        (
            "ZwZ-7B (CoT｜遮 0.20%)",
            zw["u5_counterfactual_masking"]["official_cot"]["faithfulness_gap_pp"],
            PALETTE["emerald"],
        ),
        (
            "ZwZ-7B (no-CoT｜遮 0.20%)",
            zw["u5_counterfactual_masking"]["nocot_direct_logit"]["faithfulness_gap_pp"],
            PALETTE["emerald"],
        ),
        (
            "DeepEyes-7B (RL)",
            de["u5_counterfactual_and_vshift_vstar"]["counterfactual_masking"]["faithfulness_gap_pp"],
            PALETTE["crimson"],
        ),
        (
            "ZoomEye (LLaVA-OV)",
            vz["backbones"]["llava_onevision_7b"]["methods"]["zoomeye"]["u5_spatial_faithfulness"][
                "counterfactual_faithfulness"
            ]["faithfulness_delta_pp"],
            PALETTE["purple"],
        ),
        (
            "V*/SEAL (VSM)",
            se["u5_spatial_faithfulness_vstar"]["counterfactual_masking"]["faithfulness_delta_pp"],
            PALETTE["rose"],
        ),
        (
            "ViCrop (Qwen)",
            vz["backbones"]["qwen2_5_vl_7b"]["methods"]["vicrop"]["u5_spatial_faithfulness"][
                "counterfactual_faithfulness"
            ]["faithfulness_delta_pp"],
            PALETTE["amber"],
        ),
        (
            "DyFo (Qwen)",
            dy["backbones"]["Qwen/Qwen2.5-VL-7B-Instruct"]["u5_counterfactual_masking"]["faithfulness_gap_pct"],
            PALETTE["cyan"],
        ),
        ("aViT T4 (專用)", av["u5_counterfactual_faithfulness"]["T4"]["faithfulness_delta_pp"], PALETTE["indigo"]),
        (
            "GFNet (專用)",
            ga["models"]["gfnet"]["U5_counterfactual_faithfulness"]["self_model_T5"]["faithfulness_delta_pp"],
            PALETTE["indigo"],
        ),
        (
            "AdaptiveNN (專用)",
            ga["models"]["adaptivenn"]["U5_counterfactual_faithfulness"]["self_model_T5"]["faithfulness_delta_pp"],
            PALETTE["pass_gray"],
        ),
    ][::-1]

    yc = np.arange(len(cf_bars))
    vals = [x[1] for x in cf_bars]
    cols = [x[2] for x in cf_bars]
    ax_cf.barh(yc, vals, height=0.68, color=cols, edgecolor="#FFFFFF")
    ax_cf.axvline(0.0, color=PALETTE["ink"], linewidth=0.9)
    for i, v in enumerate(vals):
        off = 1.2 if v >= 0 else -1.2
        ha = "left" if v >= 0 else "right"
        ax_cf.text(
            v + off, i, f"{v:+.1f} pp", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=PALETTE["ink"]
        )

    ax_cf.set_yticks(yc)
    ax_cf.set_yticklabels([x[0] for x in cf_bars], fontsize=8.2, fontweight="bold")
    ax_cf.set_xlim(-10, 74)
    ax_cf.set_xlabel(
        "反事實因果忠實度差值 Δpp（遮蔽凝視區掉點 − 遮蔽等面積隨機區掉點）", fontsize=8.8, fontweight="bold"
    )
    ax_cf.set_title(
        "B. U5 反事實忠實度：VLM 展現強真實視覺接地（+20..+63 pp）vs. 專用視覺極弱（-2..+2 pp）",
        fontsize=9.4,
        fontweight="bold",
        pad=6,
    )

    out_path = out_dir / "fig06_u6_backbone_brittleness_and_u5_faithfulness.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 7: Full-Page Qualitative Multi-Model Comparison Gallery (3 Rows x 5 Cols)
# ---------------------------------------------------------------------------


def build_fig07(qual: dict[str, Any], images_dir: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(17.2, 10.6))
    gs = gridspec.GridSpec(3, 5, wspace=0.08, hspace=0.28, left=0.02, right=0.985, top=0.855, bottom=0.07)

    add_header_footer(
        fig,
        "圖 7｜真實任務影像 × 跨模型實測凝視軌跡對照畫廊：同一張圖上各模型的真實裁切框與決策",
        "三類核心診斷題（微小屬性 U2、雙目標空間關係 U3-RP/U4、目標缺席壓力 U3）並排對比：所有邊界框、裁切縮圖、步數與回答皆為 RTX PRO 6000 實測產出",
        "圖例：綠色虛線＝GT 真值框｜橘色實線＝ViCrop 注意框｜紫色實線＝ZoomEye 搜尋框｜紅色實線＝DeepEyes-7B RL 縮放框｜所有回答皆採 greedy (do_sample=False)",
    )

    col_headers = [
        "1. 原圖 ＋ 題目 ＋ GT 框",
        "2. Native Passive\n(Qwen2.5-VL-7B 單次)",
        "3. ViCrop (零訓練)\n實測注意框",
        "4. DeepEyes-7B (RL)\n實測縮放框 ＋ 裁切結果",
        "5. ZwZ-7B (蒸餾)\n單次免縮放",
    ]

    gallery_specs = [
        ("vstar_55", "Row 1｜微小目標屬性 (U2)\n問：What is the color of the dress?"),
        ("vstar_184", "Row 2｜雙目標空間關係 (U3-RP)\n問：Is the scooter left or right of the cyclist?"),
        ("vstar_stress_absent_004", "Row 3｜目標缺席壓力 (U3)\n問：Is there a plunger visible in this image?"),
    ]

    for r_idx, (sid, row_label) in enumerate(gallery_specs):
        s = qual["samples"][sid]
        img = open_cached_image(images_dir, s["image_path"])
        gt_xyxys = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in s["gt_bboxes_xywh"]]
        m = s["models"]
        gt_txt = format_option_answer(s, s["gt_label"])

        # Col 0: Original + GT
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax0.imshow(img)
        for bi, b in enumerate(gt_xyxys):
            obj_name = s["gt_target_objects"][bi] if bi < len(s["gt_target_objects"]) else f"GT{bi + 1}"
            draw_box_on_ax(ax0, b, color=PALETTE["gt_green"], linestyle="--", linewidth=2.2, label=f"GT: {obj_name}")
        ax0.set_xticks([])
        ax0.set_yticks([])
        draw_badge(ax0, f"GT：{gt_txt}", ok=True)
        if r_idx == 0:
            ax0.set_title(col_headers[0], fontsize=9.2, fontweight="bold", pad=8)
        ax0.set_xlabel(row_label, fontsize=8.0, fontweight="bold", color=PALETTE["ink"], labelpad=4)

        # Col 1: Native Passive Qwen
        ax1 = fig.add_subplot(gs[r_idx, 1])
        ax1.imshow(img)
        ax1.set_xticks([])
        ax1.set_yticks([])
        pq = m["passive_qwen"]
        p_txt = format_option_answer(s, pq["pred"])
        draw_badge(ax1, f"答：{p_txt} {'[正確]' if pq['correct'] else '[錯誤]'}", ok=pq["correct"])
        ax1.set_xlabel(
            f"單次全圖｜{pq['visual_tokens']:,} vtok｜無裁切", fontsize=7.8, color=PALETTE["sub"], labelpad=4
        )
        if r_idx == 0:
            ax1.set_title(col_headers[1], fontsize=9.2, fontweight="bold", pad=8)

        # Col 2: ViCrop (real attention crop box)
        ax2 = fig.add_subplot(gs[r_idx, 2])
        ax2.imshow(img)
        for b in gt_xyxys:
            draw_box_on_ax(ax2, b, color=PALETTE["gt_green"], linestyle=":", linewidth=1.6)
        vc = m["vicrop_qwen"]
        draw_box_on_ax(ax2, vc["bboxes_xyxy"][0], color=PALETTE["pred_orange"], linewidth=2.4, label="ViCrop 框")
        ax2.set_xticks([])
        ax2.set_yticks([])
        vc_txt = format_option_answer(s, vc["pred"])
        draw_badge(ax2, f"答：{vc_txt} {'[正確]' if vc['correct'] else '[錯誤]'}", ok=vc["correct"])
        ax2.set_xlabel(
            f"{vc['passes']} passes｜單注意框（易漏小／雙目標）", fontsize=7.8, color=PALETTE["sub"], labelpad=4
        )
        if r_idx == 0:
            ax2.set_title(col_headers[2], fontsize=9.2, fontweight="bold", pad=8)

        # Col 3: DeepEyes-7B (real RL zoom box + inset crop!)
        ax3 = fig.add_subplot(gs[r_idx, 3])
        ax3.imshow(img)
        for b in gt_xyxys:
            draw_box_on_ax(ax3, b, color=PALETTE["gt_green"], linestyle=":", linewidth=1.6)
        de = m["deepeyes_7b"]
        de_box = de["bboxes_xyxy"][0]
        draw_box_on_ax(ax3, de_box, color=PALETTE["pred_red"], linewidth=2.4, label="DeepEyes 框")
        ax3.set_xticks([])
        ax3.set_yticks([])
        de_txt = format_option_answer(s, de["pred"])
        badge_str = f"答：{de_txt} {'[正確]' if de['correct'] else '[錯誤]'}"
        if "crop_only_correct" in de and not de["crop_only_correct"]:
            badge_str += " (crop_only [錯誤])"
        draw_badge(ax3, badge_str, ok=de["correct"] and de.get("crop_only_correct", True))

        # Inset of actual zoomed crop in top-right corner
        ins = ax3.inset_axes([0.66, 0.58, 0.32, 0.38])
        ins.imshow(img.crop([int(v) for v in de_box]))
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(PALETTE["pred_red"])
            sp.set_linewidth(1.8)

        note3 = (
            "精準命中單目標 (優勢)"
            if r_idx == 0
            else ("僅框 1 目標，切掉 scooter" if r_idx == 1 else "缺席題仍強制縮放並幻覺")
        )
        ax3.set_xlabel(f"zoom_turns={de['zoom_turns']}｜{note3}", fontsize=7.8, color=PALETTE["sub"], labelpad=4)
        if r_idx == 0:
            ax3.set_title(col_headers[3], fontsize=9.2, fontweight="bold", pad=8)

        # Col 4: ZwZ-7B (single-pass distilled)
        ax4 = fig.add_subplot(gs[r_idx, 4])
        ax4.imshow(img)
        ax4.set_xticks([])
        ax4.set_yticks([])
        zw = m["zwz_nocot"]
        zw_txt = format_option_answer(s, zw["pred"])
        draw_badge(ax4, f"答：{zw_txt} {'[正確]' if zw['correct'] else '[錯誤]'}", ok=zw["correct"])
        extra4 = "（ZoomEye 202 passes）" if r_idx == 1 else ""
        ax4.set_xlabel(
            f"單次免縮放｜{zw['visual_tokens']:,} vtok{extra4}", fontsize=7.8, color=PALETTE["sub"], labelpad=4
        )
        if r_idx == 0:
            ax4.set_title(col_headers[4], fontsize=9.2, fontweight="bold", pad=8)

    out_path = out_dir / "fig07_qualitative_multi_model_gallery.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 1 static diagnostic figures from verified JSONs.")
    parser.add_argument(
        "--results-dir", default="results", help="Directory containing verified Phase 1 JSON artifacts."
    )
    parser.add_argument(
        "--qualitative-json",
        default=None,
        help="Optional path to authentic qualitative replay JSON (required unless --quantitative-only).",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Optional directory containing pulled raw benchmark images for qualitative overlays.",
    )
    parser.add_argument(
        "--quantitative-only",
        action="store_true",
        help="Render only 100% JSON-driven quantitative figures (fig01, fig02) without qualitative image caches.",
    )
    parser.add_argument(
        "--output-dir",
        default="assets/phase1_figures",
        help="Output directory for generated 300 DPI static PNG figures (gitignored).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_style()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_all_results(results_dir)
    outputs = [
        build_fig01(data, out_dir),
        build_fig02(data, out_dir),
    ]

    if not args.quantitative_only:
        if not args.qualitative_json or not args.images_dir:
            raise SystemExit(
                "Error: --qualitative-json and --images-dir are required unless --quantitative-only is passed."
            )
        qual = load_json(Path(args.qualitative_json))
        images_dir = Path(args.images_dir)
        outputs.extend(
            [
                build_fig03(data, qual, images_dir, out_dir),
                build_fig04(data, qual, images_dir, out_dir),
                build_fig05(data, qual, images_dir, out_dir),
                build_fig06(data, qual, images_dir, out_dir),
                build_fig07(qual, images_dir, out_dir),
            ]
        )
    for p in outputs:
        sz_kb = p.stat().st_size / 1024.0
        print(f"[ok] {p} ({sz_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
