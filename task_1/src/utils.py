"""
LungGuard 2026 — Utilities (Task 1)
=====================================
"""

import glob as glob_module
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision.transforms.functional import rotate as TF_rotate

from src.config import CFG, DEVICE
from src.models import create_model

# ============================================================
# DIRECTORY MANAGEMENT
# ============================================================


def ensure_dirs() -> None:
    """Create project directories on Drive if they don't exist."""
    dirs = [
        CFG["data_dir"],
        CFG["models_dir"],
        CFG["logs_dir"],
        CFG["outputs_dir"],
        CFG["cache_dir"],
        CFG["tb_log_dir"],
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"Project dirs verified under: {CFG['project_root']}")


# ============================================================
# METRICS & VALIDATION
# ============================================================


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    threshold: float = 0.5,
) -> dict:
    """
    Run one validation pass. Returns all challenge metrics + loss.

    Metrics:
      - accuracy, precision, recall, f1 (challenge official)
      - auc_roc, specificity (report)
    """
    model.eval()
    all_logits, all_labels = [], []
    running_loss = 0.0

    for batch in loader:
        images = batch["image"].to(DEVICE, non_blocking=True)
        labels = batch["label"].float().to(DEVICE, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images).squeeze(1)
            loss   = loss_fn(logits, labels)

        running_loss += loss.item() * images.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    probs      = torch.sigmoid(all_logits).float().numpy()
    labels_np  = all_labels.int().numpy()
    preds      = (probs >= threshold).astype(int)

    tn = ((preds == 0) & (labels_np == 0)).sum()
    fp = ((preds == 1) & (labels_np == 0)).sum()

    return {
        "val_loss":    running_loss / len(labels_np),
        "accuracy":    accuracy_score(labels_np, preds),
        "precision":   precision_score(labels_np, preds, zero_division=0),
        "recall":      recall_score(labels_np, preds, zero_division=0),
        "f1":          f1_score(labels_np, preds, zero_division=0),
        "auc_roc":     roc_auc_score(labels_np, probs) if (len(np.unique(labels_np)) > 1 and not np.any(np.isnan(probs))) else 0.0,
        "specificity": tn / max(tn + fp, 1),
    }


def mixup_batch(images: torch.Tensor, labels: torch.Tensor, alpha: float):
    """
    Mixup: blends pairs of samples to create virtual training examples.
    lambda ~ Beta(alpha, alpha) — creates soft labels to prevent minority-class memorization.
    """
    lam       = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index     = torch.randperm(images.size(0), device=images.device)
    mixed_img = lam * images + (1 - lam) * images[index]
    mixed_lbl = lam * labels + (1 - lam) * labels[index]
    return mixed_img, mixed_lbl


@torch.no_grad()
def collect_probabilities(
    model: nn.Module,
    loader: DataLoader,
) -> tuple:
    """Run inference on the full loader. Returns (probabilities, labels)."""
    model.eval()
    all_logits, all_labels = [], []

    for batch in loader:
        images = batch["image"].to(DEVICE, non_blocking=True)
        labels = batch["label"].float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images).squeeze(1)

        all_logits.append(logits.cpu())
        all_labels.append(labels)

    probs     = torch.sigmoid(torch.cat(all_logits)).float().numpy()
    labels_np = torch.cat(all_labels).int().numpy()
    return probs, labels_np


def find_optimal_threshold(probs: np.ndarray, labels: np.ndarray) -> tuple:
    """
    Sweep thresholds 0.05→0.95 and return the one that maximizes F1.
    Returns (best_threshold, metrics_at_best_threshold).
    """
    thresholds   = np.arange(0.05, 0.96, 0.01)
    best_t       = 0.5
    best_f1      = 0.0
    best_metrics = {}
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0

    print(f"\n{'Threshold':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 55)

    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        m  = {
            "accuracy":    accuracy_score(labels, preds),
            "precision":   precision_score(labels, preds, zero_division=0),
            "recall":      recall_score(labels, preds, zero_division=0),
            "f1":          f1_score(labels, preds, zero_division=0),
            "auc_roc":     auc,
            "specificity": tn / max(tn + fp, 1),
        }
        if abs(t * 100 % 5) < 0.5:
            print(f"  {t:>8.2f} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
                  f"{m['recall']:>10.4f} {m['f1']:>10.4f}")
        if m["f1"] > best_f1:
            best_f1, best_t, best_metrics = m["f1"], t, m

    print("-" * 55)
    print(f"  OPTIMAL: t={best_t:.2f}  ->  "
          f"Acc={best_metrics['accuracy']:.4f}  "
          f"P={best_metrics['precision']:.4f}  "
          f"R={best_metrics['recall']:.4f}  "
          f"F1={best_metrics['f1']:.4f}")
    print(f"  AUC-ROC: {auc:.4f}  |  Specificity: {best_metrics['specificity']:.4f}")

    return best_t, best_metrics


# ============================================================
# TTA INFERENCE (k-fold ensemble)
# ============================================================


def _build_tta_batches(images: torch.Tensor) -> list:
    """
    Build list of augmented image batches for TTA.
    Returns [identity, hflip (optional), rot+angle, rot-angle, ...].
    """
    batches = [images]
    if CFG["tta_hflip"]:
        batches.append(torch.flip(images, dims=[3]))
    for angle in CFG["tta_angles"]:
        rotated = torch.stack([TF_rotate(img.cpu(), angle) for img in images]).to(DEVICE)
        batches.append(rotated)
    return batches


@torch.no_grad()
def tta_collect_probabilities(
    models: list,
    loader: DataLoader,
) -> tuple:
    """
    TTA ensemble inference for evaluation (returns labels too).

    Total passes per image: (1 + tta_hflip + len(tta_angles)) × n_models
    e.g. 4 TTA passes × 5 folds = 20 forward passes per image.

    Returns (probs, labels).
    """
    for model in models:
        model.eval()

    all_probs, all_labels = [], []

    for batch in loader:
        images = batch["image"].to(DEVICE, non_blocking=True)
        labels = batch["label"].float()

        tta_batches = _build_tta_batches(images)
        pass_probs  = []

        for aug in tta_batches:
            model_probs = []
            for model in models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(aug).squeeze(1)
                model_probs.append(torch.sigmoid(logits).cpu())
            pass_probs.append(torch.stack(model_probs).mean(0))

        all_probs.append(torch.stack(pass_probs).mean(0).float().numpy())
        all_labels.append(labels.int().numpy())

    return np.concatenate(all_probs), np.concatenate(all_labels)


@torch.no_grad()
def tta_ensemble_predict(
    models: list,
    loader: DataLoader,
) -> np.ndarray:
    """
    TTA ensemble inference on test set (no labels).
    Returns probabilities array shape (n_images,).
    """
    for model in models:
        model.eval()

    all_probs = []

    for batch in loader:
        images      = batch["image"].to(DEVICE, non_blocking=True)
        tta_batches = _build_tta_batches(images)
        pass_probs  = []

        for aug in tta_batches:
            model_probs = []
            for model in models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(aug).squeeze(1)
                model_probs.append(torch.sigmoid(logits).cpu())
            pass_probs.append(torch.stack(model_probs).mean(0))

        all_probs.append(torch.stack(pass_probs).mean(0).float().numpy())

    return np.concatenate(all_probs)


# ============================================================
# CHECKPOINT SAVE / LOAD
# ============================================================


def save_checkpoint(
    model: nn.Module,
    backbone_key: str,
    metrics: dict,
    epoch: int,
    fold: int,
) -> str:
    """Save best-model checkpoint for a specific fold. Returns the save path."""
    ckpt_path = os.path.join(
        CFG["models_dir"],
        f"best_{backbone_key}_fold{fold}_f1{metrics['f1']:.4f}_ep{epoch+1}.pth",
    )
    torch.save({
        "epoch":            epoch,
        "fold":             fold,
        "model_state_dict": model.state_dict(),
        "metrics":          metrics,
        "backbone_key":     backbone_key,
        "config":           CFG,
    }, ckpt_path)
    return ckpt_path


def save_resume_checkpoint(
    backbone_key: str,
    fold: int,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    best_f1: float,
    best_metrics: dict,
    best_ckpt_path: str,
    net_train_time: float,
    epochs_no_improve: int = 0,
    training_complete: bool = False,
) -> str:
    """Save full training state for Colab resume (one file per fold)."""
    resume_path = os.path.join(CFG["models_dir"], f"resume_{backbone_key}_fold{fold}.pth")
    torch.save({
        "backbone_key":         backbone_key,
        "fold":                 fold,
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict":    scaler.state_dict(),
        "best_f1":              best_f1,
        "best_metrics":         best_metrics,
        "best_ckpt_path":       best_ckpt_path,
        "net_train_time":       net_train_time,
        "epochs_no_improve":    epochs_no_improve,
        "training_complete":    training_complete,
        "config":               CFG,
    }, resume_path)
    return resume_path


def load_resume_checkpoint(backbone_key: str, fold: int) -> dict | None:
    """Load resume checkpoint for a specific fold. Returns None if not found."""
    resume_path = os.path.join(CFG["models_dir"], f"resume_{backbone_key}_fold{fold}.pth")
    if not os.path.exists(resume_path):
        return None
    ckpt = torch.load(resume_path, map_location=DEVICE, weights_only=False)
    print(f"  Found resume: fold {fold} epoch {ckpt['epoch']+1}/{CFG['epochs']} "
          f"best F1={ckpt['best_f1']:.4f}")
    return ckpt


def load_checkpoint(backbone_key: str, fold: int) -> tuple:
    """Load the best checkpoint for a specific fold. Returns (model, metrics)."""
    pattern = os.path.join(CFG["models_dir"], f"best_{backbone_key}_fold{fold}_*.pth")
    matches = sorted(glob_module.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No checkpoint for '{backbone_key}' fold {fold} in {CFG['models_dir']}"
        )
    ckpt_path = matches[-1]
    print(f"  Loading: {ckpt_path}")
    model = create_model(backbone_key)
    ckpt  = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"    Fold {fold} | ep={ckpt['epoch']+1} | F1={ckpt['metrics']['f1']:.4f}")
    return model, ckpt["metrics"]


def load_all_fold_checkpoints(backbone_key: str) -> list:
    """
    Load all n_folds checkpoints for a backbone.
    Returns list of (model, metrics) tuples, one per fold.
    """
    results = []
    for fold in range(1, CFG["n_folds"] + 1):
        model, metrics = load_checkpoint(backbone_key, fold)
        model.eval()
        results.append((model, metrics))
    return results


def _all_fold_checkpoints_ready(backbone_key: str) -> bool:
    """Return True if best_*.pth exists for every fold."""
    return all(
        glob_module.glob(
            os.path.join(CFG["models_dir"], f"best_{backbone_key}_fold{f}_*.pth")
        )
        for f in range(1, CFG["n_folds"] + 1)
    )


# ============================================================
# TRAINING METADATA (threshold → JSON)
# ============================================================

METADATA_FILENAME = "training_metadata.json"


def save_training_metadata(ensemble_threshold: float, ensemble_metrics: dict) -> str:
    """Save OOF ensemble threshold and metrics to JSON. Used by predict.py."""
    metadata = {
        "ensemble_threshold": ensemble_threshold,
        "ensemble_metrics":   {k: float(v) for k, v in ensemble_metrics.items()},
        "backbone":           "convnext",
        "n_folds":            CFG["n_folds"],
        "tta_hflip":          CFG["tta_hflip"],
        "tta_angles":         CFG["tta_angles"],
    }
    out_path = os.path.join(CFG["models_dir"], METADATA_FILENAME)
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Training metadata saved to: {out_path}")
    return out_path


def load_training_metadata() -> dict:
    """Load training metadata JSON. Raises FileNotFoundError if not found."""
    meta_path = os.path.join(CFG["models_dir"], METADATA_FILENAME)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Training metadata not found at {meta_path}. Run train_pipeline.py first."
        )
    with open(meta_path) as f:
        metadata = json.load(f)
    print(f"Loaded training metadata: threshold={metadata['ensemble_threshold']:.4f}")
    return metadata


# ============================================================
# SUBMISSION
# ============================================================


def generate_submission(
    filenames: list,
    probs: np.ndarray,
    threshold: float,
    output_path: str,
) -> None:
    """Generate submission CSV. Format: file_name;label;confidence."""
    preds = np.where(probs >= threshold, "Nodule", "No Finding")
    df    = pd.DataFrame({"file_name": filenames, "label": preds, "confidence": probs})
    df.to_csv(output_path, sep=";", index=False)
    n_pos = (preds == "Nodule").sum()
    print(f"\nSubmission saved to: {output_path}")
    print(f"  Total: {len(df)} | Nodule: {n_pos} | No Finding: {len(df) - n_pos}")
