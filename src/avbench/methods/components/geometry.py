"""Pure-Python / NumPy geometry utilities for bounding boxes, heatmaps, and AnyRes grids."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np


def normalize_boxes_xyxy(
    bboxes_xywh: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    *,
    pad_ratio: float = 0.20,
) -> list[tuple[float, float, float, float]]:
    """Convert xywh boxes (pixel or normalized) into padded, strictly [0, 1]-clipped xyxy."""
    out: list[tuple[float, float, float, float]] = []
    if img_w <= 0 or img_h <= 0:
        return out
    eps = 1e-4
    for box in bboxes_xywh:
        bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
            nx, ny, nw, nh = bx, by, bw, bh
        else:
            nx, ny, nw, nh = bx / img_w, by / img_h, bw / img_w, bh / img_h
        px = nw * pad_ratio
        py = nh * pad_ratio
        x1 = max(0.0, min(1.0 - eps, nx - px))
        y1 = max(0.0, min(1.0 - eps, ny - py))
        x2 = min(1.0, max(x1 + eps, nx + nw + px))
        y2 = min(1.0, max(y1 + eps, ny + nh + py))
        out.append((x1, y1, x2, y2))
    return out


def classify_dual_bbox_geometry(
    bboxes_xywh: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    *,
    axis_thresh: float = 0.15,
) -> Literal["single_or_empty", "axis_aligned", "diagonal"]:
    """Classify V*Bench RP dual-bbox geometry into single/empty, axis-aligned, or diagonal."""
    if len(bboxes_xywh) < 2 or img_w <= 0 or img_h <= 0:
        return "single_or_empty"

    centers: list[tuple[float, float]] = []
    for box in bboxes_xywh[:2]:
        bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
            cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        else:
            cx, cy = (bx + 0.5 * bw) / float(img_w), (by + 0.5 * bh) / float(img_h)
        centers.append((cx, cy))

    dx = abs(centers[0][0] - centers[1][0])
    dy = abs(centers[0][1] - centers[1][1])
    if dx > axis_thresh and dy > axis_thresh:
        return "diagonal"
    return "axis_aligned"


def classify_vstar_rp_distance_bin(
    bboxes_xywh: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    """Compute normalized Euclidean center distance and bin for V*Bench RP dual-bbox items.

    Bins:
      - ``single_or_empty``: fewer than 2 bboxes
      - ``dist_le_0.125``: ``dist <= 0.125`` (inside tight NMS radius)
      - ``dist_0.125_to_0.20``: ``0.125 < dist <= 0.20`` (affected by ``nms_radius_frac=0.20``)
      - ``dist_gt_0.20``: ``dist > 0.20`` (outside ``nms_radius_frac=0.20``)
    """
    if len(bboxes_xywh) < 2 or img_w <= 0 or img_h <= 0:
        return {"bin": "single_or_empty", "center_dist_norm": -1.0}

    centers: list[tuple[float, float]] = []
    for box in bboxes_xywh[:2]:
        bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if max(bx + bw, by + bh) <= 1.05 and max(img_w, img_h) > 16:
            cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        else:
            cx, cy = (bx + 0.5 * bw) / float(img_w), (by + 0.5 * bh) / float(img_h)
        centers.append((cx, cy))

    dist = math.hypot(centers[0][0] - centers[1][0], centers[0][1] - centers[1][1])
    if dist <= 0.125:
        bname: Literal["dist_le_0.125", "dist_0.125_to_0.20", "dist_gt_0.20"] = "dist_le_0.125"
    elif dist <= 0.20:
        bname = "dist_0.125_to_0.20"
    else:
        bname = "dist_gt_0.20"
    return {"bin": bname, "center_dist_norm": round(dist, 6)}


def compute_llava_anyres_unpadded_shape(
    orig_h: int,
    orig_w: int,
    num_patch_h: int,
    num_patch_w: int,
    *,
    base_grid: int = 27,
    max_num_patches: int = 9,
) -> tuple[int, int]:
    """Exact mirror of ``LlavaOnevisionModel.pack_image_features`` unpadding + anyres_max cap.

    Returns ``(unpad_h, unpad_w)`` BEFORE the row-end ``image_newline`` column is concatenated,
    so the packed AnyRes feature slice has exact length ``unpad_h * (unpad_w + 1)``.
    """
    if orig_h <= 0 or orig_w <= 0 or num_patch_h <= 0 or num_patch_w <= 0:
        raise ValueError("All dimensions must be strictly positive.")
    curr_h = int(num_patch_h) * int(base_grid)
    curr_w = int(num_patch_w) * int(base_grid)
    orig_ar = float(orig_w) / float(orig_h)
    curr_ar = float(curr_w) / float(curr_h)
    if orig_ar > curr_ar:
        scale = float(curr_w) / float(orig_w)
        new_h = int(round(orig_h * scale, 7))
        pad = (curr_h - new_h) // 2
        unpad_h = curr_h - 2 * pad
        unpad_w = curr_w
    else:
        scale = float(curr_h) / float(orig_h)
        new_w = int(round(orig_w * scale, 7))
        pad = (curr_w - new_w) // 2
        unpad_h = curr_h
        unpad_w = curr_w - 2 * pad

    ratio = math.sqrt((unpad_h * unpad_w) / float(max_num_patches * base_grid * base_grid))
    if ratio > 1.1:
        unpad_h = int(unpad_h // ratio)
        unpad_w = int(unpad_w // ratio)
    return max(1, int(unpad_h)), max(1, int(unpad_w))


def extract_topk_heatmap_boxes_xyxy(
    hmap: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    k: int = 2,
    box_frac: float = 0.25,
    nms_radius_frac: float = 0.20,
) -> tuple[list[tuple[float, float, float, float]], float]:
    """Extract top-K non-overlapping peak boxes (xyxy pixel coords) and top-1 peak z-score SNR."""
    arr = np.asarray(hmap, dtype=np.float64)
    gh, gw = arr.shape
    mean_v = float(np.mean(arr))
    std_v = max(float(np.std(arr)), 1e-8)

    bw = max(img_w * box_frac, 112.0)
    bh = max(img_h * box_frac, 112.0)
    rad_r = max(1, int(round(gh * nms_radius_frac)))
    rad_c = max(1, int(round(gw * nms_radius_frac)))

    work = arr.copy()
    boxes: list[tuple[float, float, float, float]] = []
    top1_snr = 0.0
    for idx in range(max(1, int(k))):
        if not np.isfinite(work).any():
            break
        flat_idx = int(np.argmax(work))
        pr, pc = divmod(flat_idx, gw)
        peak_val = float(work[pr, pc])
        if not math.isfinite(peak_val):
            break
        if idx == 0:
            top1_snr = (float(arr[pr, pc]) - mean_v) / std_v
        cx = (pc + 0.5) / float(gw) * img_w
        cy = (pr + 0.5) / float(gh) * img_h
        x1 = max(0.0, cx - 0.5 * bw)
        y1 = max(0.0, cy - 0.5 * bh)
        x2 = min(float(img_w), cx + 0.5 * bw)
        y2 = min(float(img_h), cy + 0.5 * bh)
        boxes.append((x1, y1, x2, y2))
        r_lo = max(0, pr - rad_r)
        r_hi = min(gh, pr + rad_r + 1)
        c_lo = max(0, pc - rad_c)
        c_hi = min(gw, pc + rad_c + 1)
        work[r_lo:r_hi, c_lo:c_hi] = -np.inf

    if not boxes:
        boxes.append((0.0, 0.0, float(img_w), float(img_h)))
    return boxes, float(top1_snr)
