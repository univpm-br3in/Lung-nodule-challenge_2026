# LungGuard 2026 — Task 2: Nodule Localization — Dataset
#
# Coordinate chain:  original px  →  letterbox 512px  →  ÷4  →  heatmap 128px
# Heatmap target:    sum of Gaussians, amplitude = confidence / 3.0, σ = CFG["sigma"]

import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import Dataset

from src.config import CFG

# ImageNet normalisation — identical to Task 1 (frozen backbone requires same distribution)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Coordinate helpers ────────────────────────────────────────────────────────

def _letterbox_params(orig_h: int, orig_w: int, target: int = 512) -> Tuple[float, int, int]:
    scale = target / max(orig_h, orig_w)
    pad_x = (target - round(orig_w * scale)) // 2
    pad_y = (target - round(orig_h * scale)) // 2
    return scale, pad_x, pad_y


def letterbox_coords(x: float, y: float, scale: float, pad_x: int, pad_y: int) -> Tuple[float, float]:
    return x * scale + pad_x, y * scale + pad_y


def inv_letterbox_coords(x: float, y: float, scale: float, pad_x: int, pad_y: int) -> Tuple[float, float]:
    return (x - pad_x) / scale, (y - pad_y) / scale


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess_image(img_bgr: np.ndarray, target: int = 512) -> Tuple[np.ndarray, float, int, int]:
    """CLAHE + bilateral + letterbox → (3, target, target) float32, ImageNet-normalised."""
    orig_h, orig_w = img_bgr.shape[:2]

    if img_bgr.dtype == np.uint16:
        img_bgr = (img_bgr / 256).astype(np.uint8)

    if img_bgr.ndim == 2:
        gray = img_bgr
    elif img_bgr.shape[2] == 4:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=CFG["clahe_clip_limit"],
                                tileGridSize=(CFG["clahe_grid_size"],) * 2)
    denoised = cv2.bilateralFilter(clahe.apply(gray), d=5, sigmaColor=75, sigmaSpace=75)
    img3     = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)

    scale, pad_x, pad_y = _letterbox_params(orig_h, orig_w, target)
    new_h, new_w = round(orig_h * scale), round(orig_w * scale)
    resized  = cv2.resize(img3, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target, target, 3), dtype=np.uint8)
    canvas[pad_y: pad_y + new_h, pad_x: pad_x + new_w] = resized

    rgb    = canvas[:, :, ::-1].astype(np.float32) / 255.0
    tensor = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)   # HWC → CHW
    return tensor, scale, pad_x, pad_y


# ── Heatmap generation ────────────────────────────────────────────────────────

def make_heatmap(annotations: List[Dict], scale: float, pad_x: int, pad_y: int) -> np.ndarray:
    """Build a (heatmap_size, heatmap_size) float32 target heatmap."""
    size  = CFG["heatmap_size"]
    sigma = CFG["sigma"]
    hm    = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    for ann in annotations:
        x_512, y_512 = letterbox_coords(ann["x"], ann["y"], scale, pad_x, pad_y)
        x_hm, y_hm  = x_512 / 4.0, y_512 / 4.0
        amplitude    = ann["confidence"] / 3.0
        # Dynamic sigma: wider Gaussian for low-confidence (imprecise) annotations
        sigma = CFG["sigma"] if ann["confidence"] >= CFG["sigma_conf_threshold"] else CFG["sigma_low_conf"]
        hm += amplitude * np.exp(-((xx - x_hm) ** 2 + (yy - y_hm) ** 2) / (2 * sigma ** 2))

    return np.clip(hm, 0.0, 1.0)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_dataframe() -> pd.DataFrame:
    """Load localization_labels.csv → one row per image with annotations list."""
    df = pd.read_csv(CFG["loc_csv"], sep=",")   # original format: comma-separated, dot decimals
    df["confidence"] = df["confidence"].fillna(1.0)

    records = []
    for fname, group in df.groupby("file_name"):
        records.append({
            "file_name":   fname,
            "image_path":  os.path.join(CFG["lidc_dir"], fname),
            "patient_id":  Path(fname).stem,
            "annotations": [
                {"x": r["x"], "y": r["y"], "confidence": r["confidence"]}
                for _, r in group.iterrows()
            ],
        })

    out = pd.DataFrame(records)
    n_ann = sum(len(r) for r in out["annotations"])
    print(f"Localization dataset: {len(out)} images, {n_ann} annotations")
    return out


def get_kfold_data(df: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Patient-aware K-fold splits. Returns list of (train_df, val_df) per fold."""
    gkf    = GroupKFold(n_splits=CFG["n_folds"])
    splits = [
        (df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True))
        for tr, va in gkf.split(df.index, groups=df["patient_id"])
    ]
    sizes = [(len(t), len(v)) for t, v in splits]
    print(f"{CFG['n_folds']}-fold CV — train: {[s[0] for s in sizes]}  val: {[s[1] for s in sizes]}")
    return splits


# ── Dataset ───────────────────────────────────────────────────────────────────

class LocalizationDataset(Dataset):
    """Returns {"image": (3,512,512), "heatmap": (1,128,128), "file_name", "scale", "pad_x", "pad_y"}."""

    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df      = df
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row    = self.df.iloc[idx]
        img    = cv2.imread(row["image_path"], cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {row['image_path']}")

        tensor, scale, pad_x, pad_y = preprocess_image(img, CFG["image_size"])
        annotations = row["annotations"]

        if self.augment:
            tensor, annotations = _augment(tensor, annotations, scale, pad_x, pad_y)

        hm = make_heatmap(annotations, scale, pad_x, pad_y)
        return {
            "image":     torch.from_numpy(tensor),
            "heatmap":   torch.from_numpy(hm).unsqueeze(0),
            "file_name": row["file_name"],
            "scale":     scale,
            "pad_x":     pad_x,
            "pad_y":     pad_y,
        }


# ── Augmentation ──────────────────────────────────────────────────────────────

def _augment(
    tensor: np.ndarray,
    annotations: List[Dict],
    scale: float,
    pad_x: int,
    pad_y: int,
) -> Tuple[np.ndarray, List[Dict]]:
    """Random H-flip (50%) and rotation ±15° (50%). Coordinates updated jointly."""
    _, H, W = tensor.shape
    img = tensor.transpose(1, 2, 0)          # CHW → HWC
    ann = [dict(a) for a in annotations]

    if np.random.rand() < 0.5:
        img = img[:, ::-1, :].copy()
        for a in ann:
            x_512, y_512   = letterbox_coords(a["x"], a["y"], scale, pad_x, pad_y)
            a["x"], a["y"] = inv_letterbox_coords(W - 1 - x_512, y_512, scale, pad_x, pad_y)

    if np.random.rand() < 0.5:
        angle = np.random.uniform(-15, 15)
        M     = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        img   = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        for a in ann:
            x_512, y_512 = letterbox_coords(a["x"], a["y"], scale, pad_x, pad_y)
            pt           = cv2.transform(np.array([[[x_512, y_512]]], dtype=np.float32), M)[0, 0]
            a["x"], a["y"] = inv_letterbox_coords(pt[0], pt[1], scale, pad_x, pad_y)

    # Brightness shift ± (additive, does not affect coordinates)
    if np.random.rand() < 0.5:
        img = img + np.float32(np.random.uniform(-CFG["aug_brightness"], CFG["aug_brightness"]))

    # Contrast scale ± (multiplicative around zero-mean normalized image)
    if np.random.rand() < 0.5:
        img = img * np.float32(1.0 + np.random.uniform(-CFG["aug_contrast"], CFG["aug_contrast"]))

    # Gaussian noise
    if np.random.rand() < 0.5:
        img = img + np.random.normal(0.0, CFG["aug_noise_std"], img.shape).astype(np.float32)

    return img.transpose(2, 0, 1).astype(np.float32), ann   # HWC → CHW; float32 + contiguous
