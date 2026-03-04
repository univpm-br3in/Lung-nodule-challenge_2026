# LungGuard 2026 — Task 2: Nodule Localization — Configuration

import os
import random
import warnings

import numpy as np
import torch
from monai.data import set_track_meta
from monai.utils import set_determinism

warnings.filterwarnings("ignore", category=UserWarning)
set_track_meta(False)

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CFG = {
    # Directories (Drive — persistent across sessions)
    "project_root": PROJECT_ROOT,
    "models_dir":   os.path.join(PROJECT_ROOT, "models"),
    "logs_dir":     os.path.join(PROJECT_ROOT, "logs"),
    "outputs_dir":  os.path.join(PROJECT_ROOT, "outputs"),
    "tb_log_dir":   os.path.join(PROJECT_ROOT, "logs", "tensorboard"),

    # Task 1 ConvNeXtV2-B checkpoint — encoder weights only
    "backbone_ckpt": os.path.join(
        os.path.dirname(PROJECT_ROOT), "task_1", "models", "best_convnext_fold2_f10.5604_ep31.pth"
    ),

    # Dataset — local SSD (extracted from data_subset_v2.zip)
    "lidc_dir": "/content/data/lidc_png_16_bit/lidc_png_16_bit",
    "loc_csv":  os.path.join(PROJECT_ROOT, "localization_labels.csv"),

    # ── Image ─────────────────────────────────────────────────────────────────
    "image_size":       512,   # letterbox input to the network
    "heatmap_size":     128,   # decoder output (512 / 4)
    "clahe_clip_limit": 3.0,   # must match Task 1 (frozen backbone requires same distribution)
    "clahe_grid_size":  8,

    # ── Heatmap ───────────────────────────────────────────────────────────────
    "sigma":               5,   # Gaussian σ for confidence ≥ sigma_conf_threshold
    "sigma_low_conf":      8,   # Gaussian σ for confidence < sigma_conf_threshold (imprecise annotations)
    "sigma_conf_threshold": 2.0,

    # ── Model ─────────────────────────────────────────────────────────────────
    "backbone":          "convnextv2_base.fcmae_ft_in22k_in1k",
    "unfreeze_stages":   2,      # unfreeze last N encoder stages; 0 = fully frozen
    "encoder_lr":        5e-6,   # LR for unfrozen encoder stage(s)
    "compile_model":     False,  # torch.compile causes layout errors with frozen encoder + decoder

    # ── Training ──────────────────────────────────────────────────────────────
    "n_folds":                   5,
    "epochs":                  200,
    "batch_size":               16,
    "lr":                      3e-4,
    "weight_decay":            1e-4,
    "warmup_epochs":             5,
    "early_stopping_patience":  30,   # increased: MDE on ~23 samples is noisy
    "dataloader_workers":        4,
    "seed":                     42,

    # ── TTA ───────────────────────────────────────────────────────────────────
    "tta_angles": [10, -10],   # rotation angles; identity pass is always included
    "tta_hflip":  True,        # total passes: 1 (identity) + hflip + len(tta_angles) = 4

    # ── Augmentation ──────────────────────────────────────────────────────────
    "aug_brightness":  0.2,    # brightness additive shift ± (ImageNet-normalized space)
    "aug_contrast":    0.2,    # contrast multiplicative factor ± fraction
    "aug_noise_std":   0.02,   # Gaussian noise std (ImageNet-normalized space)

    # ── Inference ─────────────────────────────────────────────────────────────
    "peak_min_distance":  8,
    "peak_threshold_abs": 0.05,

    # ── Hungarian matching — validation grid search ────────────────────────────
    "match_distance_px":      118,   # 30px in 512px space × (2022/512) ≈ 118px orig (tight)
    "match_distance_px_wide": 197,   # 50px in 512px space × (2022/512) ≈ 197px orig (wide)
    "threshold_grid": [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
}

# ── Reproducibility ───────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_determinism(seed)


seed_everything(CFG["seed"])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
