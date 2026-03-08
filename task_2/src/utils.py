# LungGuard 2026 — Task 2: Nodule Localization — Utilities
#
# TTA:  identity + H-flip + rotations → average heatmaps → peak_local_max + soft-argmax
# Validation: Hungarian matching + grid search on detection threshold
# Coordinates always returned in original image pixel space.

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

from src.config import CFG, DEVICE
from src.dataset import preprocess_image, inv_letterbox_coords


# ── TTA inference ─────────────────────────────────────────────────────────────

def _rotate_heatmap(hm: np.ndarray, angle: float) -> np.ndarray:
    H, W = hm.shape
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    return cv2.warpAffine(hm, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


@torch.no_grad()
def tta_predict(model, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
    """4-pass TTA: identity, H-flip, +angle°, −angle° — returns averaged heatmap."""
    model.eval()
    tensor, scale, pad_x, pad_y = preprocess_image(img_bgr, CFG["image_size"])
    t = torch.from_numpy(tensor).unsqueeze(0).to(DEVICE)

    heatmaps = [model(t)[0, 0].cpu().numpy()]   # identity pass

    if CFG["tta_hflip"]:
        hm = model(torch.flip(t, dims=[3]))[0, 0].cpu().numpy()
        heatmaps.append(hm[:, ::-1].copy())

    for angle in CFG["tta_angles"]:
        H, W = t.shape[2], t.shape[3]
        M    = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        img_rot = cv2.warpAffine(t[0].cpu().numpy().transpose(1, 2, 0),
                                 M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        t_rot = torch.from_numpy(img_rot.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
        heatmaps.append(_rotate_heatmap(model(t_rot)[0, 0].cpu().numpy(), -angle))

    return np.mean(heatmaps, axis=0), scale, pad_x, pad_y


# ── Ensemble TTA inference ────────────────────────────────────────────────────

@torch.no_grad()
def ensemble_tta_predict(
    models: List,
    img_bgr: np.ndarray,
) -> Tuple[np.ndarray, float, int, int]:
    """Average TTA heatmaps across a list of models (k-fold ensemble)."""
    heatmaps = []
    scale, pad_x, pad_y = None, None, None
    for model in models:
        hm, sc, px, py = tta_predict(model, img_bgr)
        heatmaps.append(hm)
        scale, pad_x, pad_y = sc, px, py
    return np.mean(heatmaps, axis=0), scale, pad_x, pad_y


# ── Peak extraction ───────────────────────────────────────────────────────────

def extract_peaks(
    heatmap: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    threshold_abs: Optional[float] = None,
) -> List[Tuple[float, float, float]]:
    """
    peak_local_max + soft-argmax → (x_orig, y_orig, score) sorted by score descending.
    Falls back to global argmax if no peak exceeds threshold.
    threshold_abs: override CFG["peak_threshold_abs"] (used in grid search).
    """
    t_abs = threshold_abs if threshold_abs is not None else CFG["peak_threshold_abs"]
    coords = peak_local_max(
        heatmap,
        min_distance=CFG["peak_min_distance"],
        threshold_abs=t_abs,
    )
    if len(coords) == 0:
        y_hm, x_hm = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        coords = np.array([[y_hm, x_hm]])

    H, W    = heatmap.shape
    sigma   = CFG["sigma"]
    results = []

    for row_hm, col_hm in coords:
        # Soft-argmax in a local (2σ+1)² window for sub-pixel precision
        y0, y1 = max(0, row_hm - sigma), min(H, row_hm + sigma + 1)
        x0, x1 = max(0, col_hm - sigma), min(W, col_hm + sigma + 1)
        patch  = heatmap[y0:y1, x0:x1]
        total  = patch.sum()

        if total > 0:
            yy, xx  = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            x_hm_sub = (patch * xx).sum() / total
            y_hm_sub = (patch * yy).sum() / total
        else:
            x_hm_sub, y_hm_sub = float(col_hm), float(row_hm)

        x_orig, y_orig = inv_letterbox_coords(x_hm_sub * 4.0, y_hm_sub * 4.0, scale, pad_x, pad_y)
        results.append((x_orig, y_orig, float(heatmap[row_hm, col_hm])))

    results.sort(key=lambda t: t[2], reverse=True)
    return results


# ── Hungarian matching ────────────────────────────────────────────────────────

def hungarian_match(
    peaks: List[Tuple[float, float, float]],
    annotations: List[Dict],
    max_dist: float,
) -> Tuple[List[float], int, int]:
    """
    Optimal assignment (Hungarian) between predicted peaks and GT annotations.
    A match is valid only if distance <= max_dist.
    Returns: (matched_distances, n_missed, n_fp)
    """
    if not peaks:
        return [], len(annotations), 0
    if not annotations:
        return [], 0, len(peaks)

    cost = np.array([
        [np.sqrt((px - a["x"]) ** 2 + (py - a["y"]) ** 2) for a in annotations]
        for px, py, _ in peaks
    ])  # shape: (n_pred, n_gt)

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_dists, matched_gt, matched_pred = [], set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= max_dist:
            matched_dists.append(float(cost[r, c]))
            matched_gt.add(c)
            matched_pred.add(r)

    n_missed = len(annotations) - len(matched_gt)
    n_fp     = len(peaks) - len(matched_pred)
    return matched_dists, n_missed, n_fp


# ── Checkpoint I/O ────────────────────────────────────────────────────────────

def save_checkpoint(model, epoch: int, val_mde: float, path: str) -> None:
    sd = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
    torch.save({"epoch": epoch, "val_mde": val_mde, "state_dict": sd}, path)


def load_checkpoint(model, path: str) -> Dict:
    ckpt   = torch.load(path, map_location=DEVICE)
    target = model._orig_mod if hasattr(model, "_orig_mod") else model
    target.load_state_dict(ckpt["state_dict"])
    return ckpt


# ── Submission CSV ────────────────────────────────────────────────────────────

def write_submission(predictions: List[Dict], out_path: str) -> None:
    """Write file_name;x;y;confidence CSV in original image pixel space."""
    df = pd.DataFrame(predictions, columns=["file_name", "x", "y", "confidence"])
    df[["x", "y"]] = df[["x", "y"]].round(1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, sep=";", index=False)
    print(f"Submission saved: {out_path}  ({len(df)} rows)")
