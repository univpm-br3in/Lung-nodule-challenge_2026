# LungGuard 2026 — Task 1: Nodule Classification — Configuration

import os
import random
import warnings

import numpy as np
import torch
import monai
import timm
from monai.data import set_track_meta
from monai.utils import set_determinism

warnings.filterwarnings("ignore", category=UserWarning)

# Disable MONAI MetaTensor: returns plain torch.Tensor instead of MetaTensor.
# Required for torch.compile compatibility — MetaTensor.__torch_function__ triggers
# repeated recompilations that hit the recompile limit and crash TorchDynamo.
set_track_meta(False)

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CFG = {
    # Project directories (Drive — persistent across sessions)
    "project_root": PROJECT_ROOT,
    "models_dir":   os.path.join(PROJECT_ROOT, "models"),
    "logs_dir":     os.path.join(PROJECT_ROOT, "logs"),
    "outputs_dir":  os.path.join(PROJECT_ROOT, "outputs"),
    "tb_log_dir":   os.path.join(PROJECT_ROOT, "logs", "tensorboard"),

    # Dataset — Google Colab local SSD paths (after extracting data_subset_v2.zip to /content/).
    # If running locally, update these paths to match your environment.
    "data_dir":  "/content/data",
    "lidc_dir":  "/content/data/lidc_png_16_bit/lidc_png_16_bit",
    "nih_dir":   "/content/data/nih_filtered_images/nih_filtered_images",
    "csv_file":  "/content/data/classification_labels.csv",
    "cache_dir": "/content/monai_cache",

    # ── Image ─────────────────────────────────────────────────────────────────
    "image_size":       512,
    "clahe_clip_limit": 3.0,
    "clahe_grid_size":  8,

    # ── Model ─────────────────────────────────────────────────────────────────
    "backbones": {
        "convnext": "convnextv2_base.fcmae_ft_in22k_in1k",
    },
    "num_classes":   1,       # binary: single logit + sigmoid
    "drop_rate":     0.3,
    "compile_model": True,    # torch.compile for ~20% GPU speedup (PyTorch 2.0+)

    # ── Training ──────────────────────────────────────────────────────────────
    "epochs":                   50,
    "batch_size":               128,
    "lr":                       1e-4,
    "weight_decay":             1e-4,
    "warmup_epochs":            5,
    "mixup_alpha":              0.2,
    "llrd_decay":               0.8,
    "num_workers":              8,
    "dataloader_workers":       8,
    "early_stopping_patience":  20,
    "positive_fraction":        0.5,  # 50/50 Nodule/NoFinding in each batch

    # ── K-Fold CV ─────────────────────────────────────────────────────────────
    "n_folds":            5,
    "max_no_finding":     10_000,   # cap train No Finding per fold
    "max_val_no_finding":  3_000,   # cap val No Finding (RAM budget)

    # ── TTA (Test-Time Augmentation) ──────────────────────────────────────────
    "tta_hflip":  True,        # horizontal flip pass
    "tta_angles": [10, -10],   # rotation passes (degrees)

    # ── Misc ──────────────────────────────────────────────────────────────────
    "seed": 42,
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
print(f"Device: {DEVICE} | MONAI {monai.__version__} | timm {timm.__version__}")
