"""Spatial evidence carriers: CDF pixel foveation, coordinate-anchored pooling, isotropic canvas."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from avbench.methods.components.geometry import normalize_boxes_xyxy


def separable_monotone_cdf_warp(
    image: Image.Image,
    bboxes_xywh: Sequence[Sequence[float]],
    *,
    out_max_side: int = 768,
    density_boost: float = 8.0,
    pad_ratio: float = 0.20,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Strictly monotone separable marginal CDF pixel foveation.

    Constructs additive-floor marginal densities ``q_x(u) = 1 + boost * m_x(u)`` and
    ``q_y(v) = 1 + boost * m_y(v)``, integrates normalized CDFs ``F_x, F_y``, and inverts
    monotonically so ``u1 < u2 => src_x(u1) < src_x(u2)`` and ``v1 < v2 => src_y(v1) < src_y(v2)``.
    When ``bboxes_xywh`` is empty or ``density_boost <= 0``, ``q == 1`` identically.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, float(out_max_side) / float(max(w, h)))
    out_w = max(2, round(w * scale))
    out_h = max(2, round(h * scale))

    grid_x = np.linspace(0.0, 1.0, w, dtype=np.float64)
    grid_y = np.linspace(0.0, 1.0, h, dtype=np.float64)
    qx = np.ones(w, dtype=np.float64)
    qy = np.ones(h, dtype=np.float64)

    norm_boxes = normalize_boxes_xyxy(bboxes_xywh, w, h, pad_ratio=pad_ratio)
    if norm_boxes and density_boost > 0.0:
        mx = np.zeros(w, dtype=np.float64)
        my = np.zeros(h, dtype=np.float64)
        for x1, y1, x2, y2 in norm_boxes:
            mx[(grid_x >= x1) & (grid_x <= x2)] = 1.0
            my[(grid_y >= y1) & (grid_y <= y2)] = 1.0
        qx = 1.0 + float(density_boost) * mx
        qy = 1.0 + float(density_boost) * my

    cdf_x = np.cumsum(qx)
    cdf_x = (cdf_x - cdf_x[0]) / max(float(cdf_x[-1] - cdf_x[0]), 1e-12)
    cdf_y = np.cumsum(qy)
    cdf_y = (cdf_y - cdf_y[0]) / max(float(cdf_y[-1] - cdf_y[0]), 1e-12)

    target_u = np.linspace(0.0, 1.0, out_w, dtype=np.float64)
    target_v = np.linspace(0.0, 1.0, out_h, dtype=np.float64)
    src_x = np.interp(target_u, cdf_x, np.linspace(0.0, float(w - 1), w, dtype=np.float64))
    src_y = np.interp(target_v, cdf_y, np.linspace(0.0, float(h - 1), h, dtype=np.float64))

    arr = np.asarray(rgb, dtype=np.float32)
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1_idx = np.minimum(x0 + 1, w - 1)
    y1_idx = np.minimum(y0 + 1, h - 1)
    wx = (src_x - x0).astype(np.float32)[None, :, None]
    wy = (src_y - y0).astype(np.float32)[:, None, None]

    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1_idx[None, :]] * wx
    bot = arr[y1_idx[:, None], x0[None, :]] * (1.0 - wx) + arr[y1_idx[:, None], x1_idx[None, :]] * wx
    warped = np.clip(np.rint(top * (1.0 - wy) + bot * wy), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(warped, mode="RGB"), src_x, src_y


def build_coordinate_anchored_pool_plan(
    gh: int,
    gw: int,
    bboxes_xywh_norm: Sequence[Sequence[float]],
    *,
    pool_stride: int = 4,
    pad_ratio: float = 0.0,
    min_fg_side: int = 2,
) -> dict[str, Any]:
    """Partition a ``(gh, gw)`` visual token grid into native foreground + pooled background blocks.

    Every grid cell ``(r, c)`` belongs to exactly one output token, and every output
    token carries a strictly unique global integer coordinate ``(center_r, center_c)``
    sorted in raster order.
    """
    if gh <= 0 or gw <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({gh}, {gw}).")
    stride = max(1, int(pool_stride))

    fg_mask = np.zeros((gh, gw), dtype=bool)
    for box in bboxes_xywh_norm:
        nx, ny, nw, nh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        px = nw * pad_ratio
        py = nh * pad_ratio
        x1 = max(0.0, min(1.0, nx - px))
        y1 = max(0.0, min(1.0, ny - py))
        x2 = max(x1, min(1.0, nx + nw + px))
        y2 = max(y1, min(1.0, ny + nh + py))

        c1 = max(0, min(gw - 1, math.floor(x1 * gw)))
        r1 = max(0, min(gh - 1, math.floor(y1 * gh)))
        c2 = max(c1 + 1, min(gw, math.ceil(x2 * gw)))
        r2 = max(r1 + 1, min(gh, math.ceil(y2 * gh)))

        if min_fg_side > 1:
            if c2 - c1 < min_fg_side:
                cx = (c1 + c2) // 2
                c1 = max(0, cx - min_fg_side // 2)
                c2 = min(gw, c1 + min_fg_side)
                c1 = max(0, c2 - min_fg_side)
            if r2 - r1 < min_fg_side:
                cy = (r1 + r2) // 2
                r1 = max(0, cy - min_fg_side // 2)
                r2 = min(gh, r1 + min_fg_side)
                r1 = max(0, r2 - min_fg_side)

        fg_mask[r1:r2, c1:c2] = True

    tokens: list[dict[str, Any]] = []
    used_coords: set[tuple[int, int]] = set()
    fg_rs, fg_cs = np.where(fg_mask)
    for r, c in zip(fg_rs.tolist(), fg_cs.tolist(), strict=True):
        coord = (int(r), int(c))
        used_coords.add(coord)
        tokens.append(
            {
                "is_fg": True,
                "flat_indices": [r * gw + c],
                "center_r": coord[0],
                "center_c": coord[1],
            }
        )

    for r0 in range(0, gh, stride):
        r1 = min(gh, r0 + stride)
        for c0 in range(0, gw, stride):
            c1 = min(gw, c0 + stride)
            bg_indices: list[int] = []
            bg_coords: list[tuple[int, int]] = []
            for r in range(r0, r1):
                for c in range(c0, c1):
                    if not fg_mask[r, c]:
                        bg_indices.append(r * gw + c)
                        bg_coords.append((r, c))
            if bg_indices:
                mean_r = sum(rc[0] for rc in bg_coords) / len(bg_coords)
                mean_c = sum(rc[1] for rc in bg_coords) / len(bg_coords)
                cand = (int(round(mean_r)), int(round(mean_c)))
                if cand in used_coords:
                    avail = [rc for rc in bg_coords if rc not in used_coords]
                    cand = min(
                        avail,
                        key=lambda rc: ((rc[0] - mean_r) ** 2 + (rc[1] - mean_c) ** 2, rc[0], rc[1]),
                    )
                used_coords.add(cand)
                tokens.append(
                    {
                        "is_fg": False,
                        "flat_indices": bg_indices,
                        "center_r": cand[0],
                        "center_c": cand[1],
                    }
                )

    tokens.sort(key=lambda t: (t["center_r"], t["center_c"]))
    return {
        "gh": gh,
        "gw": gw,
        "num_native_tokens": gh * gw,
        "num_compact_tokens": len(tokens),
        "num_fg_tokens": int(fg_mask.sum()),
        "compression_ratio": float(len(tokens)) / float(gh * gw),
        "tokens": tokens,
    }


def build_isotropic_fovea_canvas(
    image: Image.Image,
    boxes_norm: Sequence[Sequence[float]],
    *,
    target_side: int = 768,
    bg_color: tuple[int, int, int] = (124, 116, 104),
    max_crops: int = 2,
    pad_frac: float = 0.08,
) -> Image.Image:
    """Build an aspect-preserving (1:1 local isotropy) fovea canvas at ``target_side x target_side``.

    Top half holds an aspect-preserving letterboxed global overview; bottom half places
    up to ``max_crops`` isotropic high-resolution crops side-by-side. If ``boxes_norm`` is
    empty, fills the full canvas with an isotropic letterboxed global view.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    canvas = Image.new("RGB", (target_side, target_side), bg_color)

    def _paste_isotropic(src: Image.Image, dst_x: int, dst_y: int, box_w: int, box_h: int) -> None:
        sw, sh = src.size
        if sw <= 0 or sh <= 0 or box_w <= 0 or box_h <= 0:
            return
        scale = min(float(box_w) / float(sw), float(box_h) / float(sh))
        nw = max(1, int(round(sw * scale)))
        nh = max(1, int(round(sh * scale)))
        resized = src.resize((nw, nh), Image.BICUBIC)
        ox = dst_x + (box_w - nw) // 2
        oy = dst_y + (box_h - nh) // 2
        canvas.paste(resized, (ox, oy))

    valid_boxes = [list(b[:4]) for b in boxes_norm if len(b) >= 4][:max_crops]
    if not valid_boxes:
        _paste_isotropic(rgb, 0, 0, target_side, target_side)
        return canvas

    top_h = target_side // 2
    bot_h = target_side - top_h
    _paste_isotropic(rgb, 0, 0, target_side, top_h)

    n_crops = len(valid_boxes)
    slot_w = target_side // n_crops
    for i, box in enumerate(valid_boxes):
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1e-4, x2 - x1)
        bh = max(1e-4, y2 - y1)
        px1 = max(0, int(math.floor((x1 - pad_frac * bw) * w)))
        py1 = max(0, int(math.floor((y1 - pad_frac * bh) * h)))
        px2 = min(w, int(math.ceil((x2 + pad_frac * bw) * w)))
        py2 = min(h, int(math.ceil((y2 + pad_frac * bh) * h)))
        if px2 <= px1 + 1 or py2 <= py1 + 1:
            crop = rgb
        else:
            crop = rgb.crop((px1, py1, px2, py2))
        sx = i * slot_w
        sw_box = slot_w if i < n_crops - 1 else (target_side - sx)
        _paste_isotropic(crop, sx, top_h, sw_box, bot_h)

    return canvas


def format_coordinate_grounded_prompt(
    question: str,
    options_block: str,
    boxes_xyxy_norm: Sequence[tuple[float, float, float, float]],
) -> str:
    """Format prompt for detached crops with explicit normalized 2D coordinates."""
    coord_lines = [
        f"Zoomed crop {idx + 1} corresponds to normalized full-image box "
        f"[x1={x1:.3f}, y1={y1:.3f}, x2={x2:.3f}, y2={y2:.3f}] (origin at top-left, [0,1]x[0,1])."
        for idx, (x1, y1, x2, y2) in enumerate(boxes_xyxy_norm)
    ]
    coord_header = "\n".join(coord_lines)
    return (
        "The first image is a low-resolution full view of the scene, followed by zoomed-in crop(s).\n"
        f"{coord_header}\n"
        "Use both the global view, the explicit normalized coordinates, and the crop(s) to answer.\n"
        f"{question}\n{options_block}\n"
        "Answer with the option's letter from the given choices directly."
    )
