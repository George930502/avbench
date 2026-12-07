"""Controlled image transforms for forensic U2 & U5 experiments.

Provides:
  - `apply_retokenization_upsample`: downsample -> upsample back to original size
    (0 new pixels, isolating re-tokenization / zoom-framing effects from true pixel gain).
  - `apply_counterfactual_mask`: mask ground-truth target bbox(es) vs area-matched
    random background bbox(es) for U5 spatial faithfulness testing.
  - `apply_vertical_shift`: shift image vertically with `mode="roll"` or `mode="pad"`
    for U5 positional-prior vs visual-evidence diagnostics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def apply_retokenization_upsample(
    image: Image.Image,
    scale_factor: float = 0.5,
    *,
    resample: int = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Downsample `image` by `scale_factor` and upsample back to its original `(W, H)`.

    Preserves exact output resolution while injecting zero new high-frequency pixels.
    """
    if not (0.0 < scale_factor <= 1.0):
        raise ValueError(f"scale_factor must be in (0, 1], got {scale_factor}")
    w, h = image.size
    if scale_factor == 1.0:
        return image.copy()
    low_w = max(1, int(round(w * scale_factor)))
    low_h = max(1, int(round(h * scale_factor)))
    down = image.resize((low_w, low_h), resample=resample)
    return down.resize((w, h), resample=resample)


def _clamp_box_xyxy(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width, int(round(box[0]))))
    y1 = max(0, min(height, int(round(box[1]))))
    x2 = max(x1, min(width, int(round(box[2]))))
    y2 = max(y1, min(height, int(round(box[3]))))
    return x1, y1, x2, y2


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def apply_counterfactual_mask(
    image: Image.Image,
    target_boxes_xyxy: Sequence[Sequence[float]],
    *,
    mode: str = "target",
    fill_value: int | tuple[int, int, int] | None = None,
    seed: int = 0,
) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Mask target bounding boxes (`mode='target'`) or area-matched random boxes (`mode='random'`).

    Returns `(masked_image, applied_boxes_xyxy)` so callers can audit exact masked regions.
    If `fill_value` is None, fills with the per-channel mean pixel value of `image`.
    """
    if mode not in ("target", "random"):
        raise ValueError(f"mode must be 'target' or 'random', got '{mode}'")

    arr = np.asarray(image).copy()
    height, width = arr.shape[0], arr.shape[1]

    if fill_value is None:
        if arr.ndim == 3:
            fill = tuple(int(round(float(arr[:, :, c].mean()))) for c in range(arr.shape[2]))
        else:
            fill = int(round(float(arr.mean())))
    else:
        fill = fill_value

    clamped_targets = [_clamp_box_xyxy(b, width, height) for b in target_boxes_xyxy]
    rng = np.random.default_rng(seed)
    applied: list[tuple[int, int, int, int]] = []

    for tx1, ty1, tx2, ty2 in clamped_targets:
        bw = tx2 - tx1
        bh = ty2 - ty1
        if bw <= 0 or bh <= 0:
            continue

        if mode == "target":
            box = (tx1, ty1, tx2, ty2)
        else:
            max_x = max(0, width - bw)
            max_y = max(0, height - bh)
            chosen: tuple[int, int, int, int] | None = None
            for _ in range(64):
                rx1 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
                ry1 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
                cand = (rx1, ry1, rx1 + bw, ry1 + bh)
                if all(not _boxes_overlap(cand, t) for t in clamped_targets):
                    chosen = cand
                    break
            if chosen is None:
                rx1 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
                ry1 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
                chosen = (rx1, ry1, rx1 + bw, ry1 + bh)
            box = chosen

        bx1, by1, bx2, by2 = box
        if arr.ndim == 3:
            arr[by1:by2, bx1:bx2, :] = fill
        else:
            arr[by1:by2, bx1:bx2] = fill
        applied.append(box)

    return Image.fromarray(arr, mode=image.mode), applied


def apply_vertical_shift(
    image: Image.Image,
    shift_px: int,
    *,
    mode: str = "roll",
    pad_value: int | tuple[int, int, int] = 0,
) -> Image.Image:
    """Shift `image` vertically by `shift_px` pixels (positive = downward, negative = upward).

    - `mode="roll"`: circular wrap-around (`np.roll` along axis 0).
    - `mode="pad"`: zero/constant padding on the vacated edge.
    """
    if mode not in ("roll", "pad"):
        raise ValueError(f"mode must be 'roll' or 'pad', got '{mode}'")

    arr = np.asarray(image)
    h = arr.shape[0]
    if shift_px == 0 or h == 0:
        return image.copy()

    if mode == "roll":
        shifted = np.roll(arr, shift=shift_px, axis=0)
        return Image.fromarray(shifted, mode=image.mode)

    out = np.empty_like(arr)
    if arr.ndim == 3:
        out[:, :, :] = pad_value
    else:
        out[:, :] = pad_value

    if shift_px > 0:
        if shift_px < h:
            out[shift_px:, ...] = arr[: h - shift_px, ...]
    else:
        s = -shift_px
        if s < h:
            out[: h - s, ...] = arr[s:, ...]

    return Image.fromarray(out, mode=image.mode)
