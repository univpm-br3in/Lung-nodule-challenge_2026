"""
LungGuard 2026 — Inference Script (Task 1)
==========================================
Loads all 5 fold checkpoints (ConvNeXtV2-B), applies TTA, and generates
the final submission CSV.

Requirements:
  - 5 trained checkpoints in models/ (produced by train_pipeline.py)
  - training_metadata.json in models/ (threshold + metrics)

Usage (on Colab):
    !python predict.py --test_dir /path/to/test_images

    # Override threshold:
    !python predict.py --test_dir /path/to/test_images --threshold 0.35
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from monai.data import CacheDataset

from src.config import CFG
from src.dataset import (
    AugmentedDataset,
    build_test_data,
    get_deterministic_transforms,
    get_val_transforms,
)
from src.utils import (
    ensure_dirs,
    generate_submission,
    load_all_fold_checkpoints,
    load_training_metadata,
    tta_ensemble_predict,
)


def main():
    parser = argparse.ArgumentParser(
        description="LungGuard 2026 — Inference (5-fold TTA ensemble)",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        required=True,
        help="Path to directory containing test images (PNG/JPG).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Default: outputs/submission_final.csv",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override ensemble threshold (default: loaded from training_metadata.json).",
    )
    args = parser.parse_args()

    # --- Mount Google Drive (Colab only) ---
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("Google Drive mounted.")
    except Exception:
        print("Drive already mounted or not on Colab — skipping.")

    ensure_dirs()

    # --- Load threshold from metadata ---
    metadata  = load_training_metadata()
    threshold = args.threshold if args.threshold is not None else metadata["ensemble_threshold"]

    n_tta = 1 + int(CFG["tta_hflip"]) + len(CFG["tta_angles"])

    # --- Load all 5 fold checkpoints ---
    print("\n" + "=" * 60)
    print("  LOADING MODELS")
    print("=" * 60)

    fold_checkpoints = load_all_fold_checkpoints("convnext")
    models           = [m for m, _ in fold_checkpoints]
    fold_f1s         = [metrics["f1"] for _, metrics in fold_checkpoints]

    _m       = models[0]._orig_mod if hasattr(models[0], "_orig_mod") else models[0]
    n_params = sum(p.numel() for p in _m.parameters())

    print(f"\n  Ensemble: {len(models)} fold models")
    print(f"  Parameters per model  : {n_params:,}")
    print(f"  Total ensemble params : {n_params * len(models):,}")
    print(f"  TTA passes per model  : {n_tta}")
    print(f"  Total forward passes  : {len(models) * n_tta}")
    print(f"  Threshold             : {threshold:.4f}")
    for i, f1 in enumerate(fold_f1s, 1):
        print(f"    Fold {i}: val F1={f1:.4f}")

    # --- Preprocess test images ---
    print("\n" + "=" * 60)
    print("  PREPROCESSING TEST IMAGES")
    print("=" * 60)

    test_dicts = build_test_data(args.test_dir)
    if not test_dicts:
        print("ERROR: No test images found. Check --test_dir.")
        sys.exit(1)

    test_base = CacheDataset(
        data=test_dicts,
        transform=get_deterministic_transforms(),
        cache_rate=1.0,
        num_workers=CFG["num_workers"],
    )
    test_ds = AugmentedDataset(test_base, get_val_transforms())
    loader  = DataLoader(
        test_ds,
        batch_size=CFG["batch_size"] * 2,
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=True,
    )

    # --- Run TTA ensemble inference ---
    print("\n" + "=" * 60)
    print("  RUNNING INFERENCE")
    print("=" * 60)
    print(f"  {len(test_dicts)} images | "
          f"{len(models)} models × {n_tta} TTA passes = {len(models)*n_tta} forward passes/image")

    t0    = time.time()
    probs = tta_ensemble_predict(models, loader)
    elapsed = time.time() - t0

    preds_pos = (probs >= threshold).sum()
    print(f"\n  Inference complete: {elapsed:.1f}s total | "
          f"{elapsed/len(test_dicts)*1000:.1f} ms/image")
    print(f"  Nodule: {preds_pos} | No Finding: {len(probs)-preds_pos} "
          f"(threshold={threshold:.4f})")

    # --- Generate submission ---
    print("\n" + "=" * 60)
    print("  GENERATING SUBMISSION")
    print("=" * 60)

    filenames   = [Path(d["image"]).name for d in test_dicts]
    output_path = args.output or os.path.join(CFG["outputs_dir"], "submission_final.csv")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    generate_submission(filenames, probs, threshold, output_path)

    print(f"\n{'='*60}")
    print("  INFERENCE COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
