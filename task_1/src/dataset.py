"""
LungGuard 2026 — Dataset & Transforms (Task 1)
===============================================
Pipeline order (critical — do NOT rearrange):

  [Deterministic — cached in RAM by CacheDataset]
  1. LoadImageCV2d      -> load PNG via cv2 (preserves 8-bit AND 16-bit)
  2. NormalizeToFloatd  -> percentile-clip (16-bit) or /255 (8-bit) -> float32 [0,1]
  3. ResizeCV2d         -> letterbox to 512x512 (preserve aspect ratio + black padding)
  4. BilateralDenoised  -> denoise preserving edges (before CLAHE)
  5. ApplyCLAHEd        -> CLAHE 3.0 on uniform 512x512 [0,1] images

  [Random — applied fresh every access, NOT cached]
  6. RandFlipd           -> horizontal flip (p=0.5)
  7. RandRotated         -> +/-10 deg (NEVER 90 deg — destroys anatomy)
  8. RandAffined         -> shift +/-7.5%, scale +/-10%
  9. RandAdjustContrastd -> random gamma correction
  10. RandScaleIntensityd -> random brightness shift
  11. RandGaussianNoised  -> slight noise for regularization
  12. RandGaussianSmoothd -> slight blur to simulate patient motion/breathing

  [Final normalization — always last, right before GPU]
  13. EnsureChannelFirstd -> (H,W) -> (1,H,W)
  14. RepeatChanneld      -> (1,H,W) -> (3,H,W) for timm pretrained models
  15. ImageNetNormalized  -> channel-wise mean/std from ImageNet
  16. ToTensord           -> numpy -> torch.Tensor
"""

import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from monai.data import CacheDataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    MapTransform,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotated,
    RandScaleIntensityd,
    RepeatChanneld,
    ToTensord,
)

from src.config import CFG

# ============================================================
# GLOBAL STATE (populated by setup_data())
# ============================================================

DF: pd.DataFrame = pd.DataFrame()
SPLITS: list = []   # list of (train_idx, val_idx) per fold

# ============================================================
# CUSTOM MONAI TRANSFORMS
# ============================================================


class LoadImageCV2d(MapTransform):
    """
    Load PNG images using cv2.IMREAD_UNCHANGED.

    Why cv2 instead of MONAI's LoadImaged/PILReader?
    PIL silently converts 16-bit PNG to 8-bit, losing dynamic range.
    cv2.IMREAD_UNCHANGED preserves the original bit depth (uint8 or uint16).
    """
    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img = cv2.imread(d[key], cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Cannot load image: {d[key]}")
            if img.ndim == 3:
                if img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            d[key] = img
        return d


class NormalizeToFloatd(MapTransform):
    """
    Convert any bit-depth image to float32 in [0, 1].

    - 16-bit (LIDC): percentile clip (1st-99th) removes scanning artifacts,
      then maps the useful dynamic range to [0, 1].
    - 8-bit (NIH): simple /255.
    """
    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img = d[key]
            if img.dtype == np.uint16:
                p1, p99 = np.percentile(img, [1, 99])
                img = np.clip(img.astype(np.float32), p1, p99)
                img = (img - p1) / max(p99 - p1, 1e-8)
            else:
                img = img.astype(np.float32) / 255.0
            d[key] = img
        return d


class ResizeCV2d(MapTransform):
    """
    Letterbox resize: scale to fit target size preserving aspect ratio,
    then pad with black (zero) to reach exact (size, size).
    """
    def __init__(self, keys, size: int):
        super().__init__(keys)
        self.size = size

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img = d[key]
            h, w = img.shape[:2]
            scale = self.size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.zeros((self.size, self.size), dtype=resized.dtype)
            top  = (self.size - new_h) // 2
            left = (self.size - new_w) // 2
            canvas[top:top + new_h, left:left + new_w] = resized
            d[key] = canvas
        return d


class BilateralDenoised(MapTransform):
    """
    Bilateral filter: reduces noise while preserving edges (nodule borders).
    Applied BEFORE CLAHE to prevent CLAHE from amplifying noise.

    Input/Output: float32 [0,1] -> uint8 internally -> back to float32 [0,1].
    """
    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img_uint8    = (d[key] * 255).astype(np.uint8)
            img_denoised = cv2.bilateralFilter(img_uint8, d=5, sigmaColor=25, sigmaSpace=25)
            d[key]       = img_denoised.astype(np.float32) / 255.0
        return d


class ApplyCLAHEd(MapTransform):
    """
    Contrast Limited Adaptive Histogram Equalization.

    Applied AFTER resize (consistent 512x512 tile grid) and AFTER denoising.
    Input: float32 [0,1] -> uint8 internally -> back to float32 [0,1].
    """
    def __init__(self, keys, clip_limit: float = 3.0, grid_size: int = 8):
        super().__init__(keys)
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(grid_size, grid_size),
        )

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img_uint8  = (d[key] * 255).astype(np.uint8)
            img_clahe  = self.clahe.apply(img_uint8)
            d[key]     = img_clahe.astype(np.float32) / 255.0
        return d


class ImageNetNormalized(MapTransform):
    """
    Channel-wise normalization with ImageNet statistics.
    Must be applied as the LAST transform before the model forward pass.

    Input: (3, H, W) float32 in [0, 1].
    Output: (3, H, W) float32 centered around 0.
    """
    MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).reshape(3, 1, 1)
    STD  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).reshape(3, 1, 1)

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            img = d[key]
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img, dtype=torch.float32)
            d[key] = (img - self.MEAN) / self.STD
        return d


# ============================================================
# TRANSFORM PIPELINES
# ============================================================


def get_deterministic_transforms() -> Compose:
    """
    Cached in RAM by CacheDataset (computed once per image).
    Load -> normalize bit-depth -> resize (letterbox) -> denoise -> CLAHE.
    Output: (512, 512) float32 in [0, 1], clean and contrast-enhanced.
    """
    return Compose([
        LoadImageCV2d(keys="image"),
        NormalizeToFloatd(keys="image"),
        ResizeCV2d(keys="image", size=CFG["image_size"]),
        BilateralDenoised(keys="image"),
        ApplyCLAHEd(
            keys="image",
            clip_limit=CFG["clahe_clip_limit"],
            grid_size=CFG["clahe_grid_size"],
        ),
    ])


def _final_norm_block() -> list:
    """Channel expansion + ImageNet normalization (shared by train and val)."""
    return [
        RepeatChanneld(keys="image", repeats=3),
        ImageNetNormalized(keys="image"),
        ToTensord(keys=["image", "label"]),
    ]


def get_train_augmentations() -> Compose:
    """
    Random augmentations (fresh every access, NOT cached).

    Order:
      1. EnsureChannelFirst  -> (H,W) -> (1,H,W)  [needed by spatial transforms]
      2. Spatial augmentations (flip, rotate, affine)
      3. Intensity augmentations (contrast, brightness, noise, blur)
      4. RepeatChannel -> (1,H,W) -> (3,H,W)
      5. ImageNet normalization (always last)
      6. ToTensor
    """
    return Compose([
        EnsureChannelFirstd(keys="image", channel_dim="no_channel"),
        RandFlipd(keys="image", spatial_axis=1, prob=0.5),
        RandRotated(
            keys="image",
            range_x=np.radians(10),
            mode="bilinear",
            padding_mode="zeros",
            prob=0.5,
        ),
        RandAffined(
            keys="image",
            translate_range=(38, 38),
            scale_range=(0.1, 0.1),
            rotate_range=0,
            mode="bilinear",
            padding_mode="zeros",
            prob=0.5,
        ),
        RandAdjustContrastd(keys="image", gamma=(0.8, 1.2), prob=0.3),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        RandGaussianNoised(keys="image", mean=0.0, std=0.02, prob=0.2),
        RandGaussianSmoothd(keys="image", sigma_x=(0.25, 0.75), sigma_y=(0.25, 0.75), prob=0.15),
        *_final_norm_block(),
    ])


def get_val_transforms() -> Compose:
    """Validation: no augmentation, only channel expansion + normalization."""
    return Compose([
        EnsureChannelFirstd(keys="image", channel_dim="no_channel"),
        *_final_norm_block(),
    ])


# ============================================================
# DATASET WRAPPER
# ============================================================


class AugmentedDataset(Dataset):
    """
    Wraps a CacheDataset (or Subset thereof) and applies per-access transforms.

    For training: augmentations applied ONLY to Nodule images (label=1).
    No Finding images get only final normalization (no random transforms).
    For validation: all images get val transforms (no augmentation).
    """
    def __init__(
        self,
        base_dataset: Union[CacheDataset, Subset],
        transforms: Compose,
        transforms_no_aug: Compose | None = None,
    ):
        self.base              = base_dataset
        self.transforms        = transforms
        self.transforms_no_aug = transforms_no_aug

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        if self.transforms_no_aug is not None and sample["label"] == 0:
            return self.transforms_no_aug(sample)
        return self.transforms(sample)


# ============================================================
# DATA LOADING & SPLITTING
# ============================================================


def load_dataframe() -> pd.DataFrame:
    """Load classification CSV and enrich with binary label, patient_id, and image path."""
    df = pd.read_csv(CFG["csv_file"], sep=";")

    df["target"] = (df["label"] == "Nodule").astype(int)

    is_lidc = df["LIDC_ID"].apply(lambda x: pd.notna(x) and str(x).strip() != "")

    df["patient_id"] = df.apply(
        lambda row: f"lidc_{Path(row['file_name']).stem}"
        if is_lidc[row.name]
        else f"nih_{row['file_name'].split('_')[0]}",
        axis=1,
    )

    df["image_path"] = df.apply(
        lambda row: os.path.join(CFG["lidc_dir"], row["file_name"])
        if is_lidc[row.name]
        else os.path.join(CFG["nih_dir"], row["file_name"]),
        axis=1,
    )

    # The CSV contains all 63k entries but data_subset_v2.zip only extracts a subset.
    # Filter to images that physically exist on disk, then reset index so that
    # positional indices (iloc) align with positions in all_base (CacheDataset).
    mask = df["image_path"].apply(os.path.exists)
    if (~mask).sum() > 0:
        print(f"  Skipped {(~mask).sum()} images not found on disk.")
    df = df[mask].reset_index(drop=True)

    n_patients = df["patient_id"].nunique()
    print(f"Total images on disk: {len(df)} | Unique patients: {n_patients}")
    print(f"  Nodule:     {df['target'].sum()} ({df['target'].mean()*100:.1f}%)")
    print(f"  No Finding: {(df['target']==0).sum()} ({(1-df['target'].mean())*100:.1f}%)")
    print(f"  LIDC: {is_lidc[mask].sum()} | NIH: {(~is_lidc[mask]).sum()}")

    return df


def get_kfold_splits(df: pd.DataFrame) -> list:
    """
    5-fold patient-aware stratified splits.

    Uses StratifiedGroupKFold to ensure:
      - No patient leakage between train and val
      - Class ratio preserved in each fold

    Returns list of (train_indices, val_indices) — positional indices into df.
    """
    groups  = df["patient_id"].values
    targets = df["target"].values

    sgkf   = StratifiedGroupKFold(n_splits=CFG["n_folds"], shuffle=True, random_state=CFG["seed"])
    splits = []

    for fold_i, (train_idx, val_idx) in enumerate(sgkf.split(df.index, targets, groups), start=1):
        train_patients = set(df.iloc[train_idx]["patient_id"])
        val_patients   = set(df.iloc[val_idx]["patient_id"])
        assert len(train_patients & val_patients) == 0, f"Patient leakage in fold {fold_i}!"
        splits.append((train_idx.tolist(), val_idx.tolist()))

    print(f"\n{CFG['n_folds']}-fold CV splits (before No Finding cap):")
    for i, (tr, va) in enumerate(splits, 1):
        n_tr_pos = df.iloc[tr]["target"].sum()
        n_va_pos = df.iloc[va]["target"].sum()
        print(f"  Fold {i}: train={len(tr)} (Nodule={n_tr_pos}) | val={len(va)} (Nodule={n_va_pos})")

    return splits


def get_fold_data(
    df: pd.DataFrame,
    train_idx: list,
    val_idx: list,
) -> tuple:
    """
    Apply No Finding cap to fold indices.

    Returns:
        train_dicts : MONAI dicts for the capped training set (used by WeightedRandomSampler)
        val_dicts   : MONAI dicts for the capped validation set
        train_pos   : df index values (= positions in all_base) for the train Subset
        val_pos     : df index values (= positions in all_base) for the val Subset
    """
    train_df = df.iloc[train_idx]
    val_df   = df.iloc[val_idx]
    rng      = np.random.RandomState(CFG["seed"])

    # Train: all Nodule + capped No Finding (one per patient)
    train_nodule = train_df[train_df["target"] == 1].index.tolist()
    nf_df        = train_df[train_df["target"] == 0].drop_duplicates("patient_id", keep="first")
    train_nf     = nf_df.index.tolist()
    if len(train_nf) > CFG["max_no_finding"]:
        train_nf = rng.choice(train_nf, size=CFG["max_no_finding"], replace=False).tolist()

    # Val: all Nodule + capped No Finding (one per patient)
    val_nodule = val_df[val_df["target"] == 1].index.tolist()
    val_nf_df  = val_df[val_df["target"] == 0].drop_duplicates("patient_id", keep="first")
    val_nf     = val_nf_df.index.tolist()
    if len(val_nf) > CFG["max_val_no_finding"]:
        val_nf = rng.choice(val_nf, size=CFG["max_val_no_finding"], replace=False).tolist()

    train_pos = train_nodule + train_nf
    val_pos   = val_nodule   + val_nf

    train_dicts = df_to_data_dicts(df, train_pos)
    val_dicts   = df_to_data_dicts(df, val_pos)

    print(f"  Train: {len(train_dicts):>5} (Nodule: {len(train_nodule):>4}, No Finding: {len(train_nf):>5})")
    print(f"  Val:   {len(val_dicts):>5} (Nodule: {len(val_nodule):>4}, No Finding: {len(val_nf):>5})")

    return train_dicts, val_dicts, train_pos, val_pos


def df_to_data_dicts(df: pd.DataFrame, indices: list) -> list:
    """Convert DataFrame rows to MONAI-compatible data dicts: {"image": path, "label": int}."""
    subset = df.iloc[indices]
    return [
        {"image": row["image_path"], "label": row["target"]}
        for _, row in subset.iterrows()
    ]


def setup_data() -> None:
    """
    Load CSV and compute all 5-fold splits.
    Populates global DF and SPLITS — call ONCE before the fold loop.
    """
    global DF, SPLITS
    DF     = load_dataframe()
    SPLITS = get_kfold_splits(DF)


# ============================================================
# DATALOADER CONSTRUCTION
# ============================================================


def build_weighted_sampler(data_dicts: list) -> WeightedRandomSampler:
    """
    WeightedRandomSampler for controlled positive/negative ratio in each batch.

    With positive_fraction=0.5, Nodule images are sampled ~N_neg/N_pos times more.
    """
    labels = np.array([d["label"] for d in data_dicts])
    n_pos  = labels.sum()
    n_neg  = len(labels) - n_pos
    pf     = CFG["positive_fraction"]

    w_pos = pf / n_pos
    w_neg = (1 - pf) / n_neg
    weights = np.where(labels == 1, w_pos, w_neg)

    print(f"  Sampler: Nodule weight={w_pos:.6f} | NoFinding weight={w_neg:.6f} "
          f"(oversampling {w_pos/w_neg:.1f}x)")

    return WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(labels),
        replacement=True,
    )


def build_all_cache(df: pd.DataFrame) -> CacheDataset:
    """
    Cache ALL images in RAM once — reused across all 5 folds via Subset.

    Call ONCE before the fold loop. Avoids re-caching at each fold (5x faster setup).
    ~15,000 images × 512×512 float32 ≈ 15 GB RAM (safe on H100 97 GB).

    Returns:
        CacheDataset where index i corresponds to df.iloc[i].
    """
    all_dicts = [
        {"image": row["image_path"], "label": row["target"]}
        for _, row in df.iterrows()
    ]
    det_transforms = get_deterministic_transforms()
    print(f"\nCaching {len(all_dicts)} images in RAM (one-time cost, reused for all folds)...")
    all_base = CacheDataset(
        data=all_dicts,
        transform=det_transforms,
        cache_rate=1.0,
        num_workers=CFG["num_workers"],
    )
    print(f"Cache complete: {len(all_base)} images ready.")
    return all_base


def build_fold_dataloaders(
    all_base: CacheDataset,
    train_dicts: list,
    val_dicts: list,
    train_pos: list,
    val_pos: list,
) -> tuple:
    """
    Build train/val DataLoaders for one fold from the pre-cached all_base.

    Uses torch.utils.data.Subset to slice the cache without re-caching.

    Args:
        all_base    : CacheDataset with ALL images (from build_all_cache)
        train_dicts : MONAI dicts for train set (for WeightedRandomSampler weights)
        val_dicts   : MONAI dicts for val set
        train_pos   : positions in all_base for the train set
        val_pos     : positions in all_base for the val set

    Returns:
        (train_loader, val_loader)
    """
    train_subset = Subset(all_base, train_pos)
    val_subset   = Subset(all_base, val_pos)

    train_dataset = AugmentedDataset(
        train_subset,
        transforms=get_train_augmentations(),
        transforms_no_aug=get_val_transforms(),
    )
    val_dataset = AugmentedDataset(val_subset, get_val_transforms())

    train_sampler = build_weighted_sampler(train_dicts)

    train_loader = DataLoader(
        train_dataset,
        batch_size=CFG["batch_size"],
        sampler=train_sampler,
        num_workers=CFG["dataloader_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=CFG["dataloader_workers"] > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CFG["batch_size"] * 2,
        shuffle=False,
        num_workers=CFG["dataloader_workers"],
        pin_memory=True,
        persistent_workers=CFG["dataloader_workers"] > 0,
    )

    print(f"  DataLoaders: train={len(train_dataset)} → {len(train_loader)} batches | "
          f"val={len(val_dataset)} → {len(val_loader)} batches")

    return train_loader, val_loader


def build_val_loader(val_dicts: list, *, val_base: CacheDataset | None = None) -> DataLoader:
    """
    Validation-only DataLoader (no sampler, no augmentation).
    If val_base is provided (pre-cached), it is reused directly.
    """
    if val_base is None:
        val_base = CacheDataset(
            data=val_dicts,
            transform=get_deterministic_transforms(),
            cache_rate=1.0,
            num_workers=CFG["num_workers"],
        )
    val_dataset = AugmentedDataset(val_base, get_val_transforms())
    return DataLoader(
        val_dataset,
        batch_size=CFG["batch_size"] * 2,
        shuffle=False,
        num_workers=CFG["dataloader_workers"],
        pin_memory=True,
        persistent_workers=CFG["dataloader_workers"] > 0,
    )


def build_test_data(test_dir: str) -> list:
    """Scan a directory for images and create MONAI data dicts (label=-1 for unknown)."""
    supported = {".png", ".jpg", ".jpeg"}
    test_dir  = Path(test_dir)
    files     = sorted(f for f in test_dir.iterdir() if f.suffix.lower() in supported)
    print(f"Found {len(files)} test images in {test_dir}")
    return [{"image": str(f), "label": -1} for f in files]
