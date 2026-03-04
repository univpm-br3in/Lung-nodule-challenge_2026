"""
LungGuard 2026 — Training Pipeline (Task 1)
============================================
5-fold CV with ConvNeXtV2-B + TTA at evaluation.

Pipeline:
  - All images cached in RAM once before the fold loop (no re-caching between folds)
  - OOF evaluation: each fold model predicts on its own held-out val set → concatenated
  - TTA ensemble: identity + H-flip + ±10° rotations (4 passes × 5 models = 20 total)
  - Inference time benchmark includes TTA overhead

Usage (on Colab):
    !python train_pipeline.py
"""

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from monai.data import CacheDataset

from src.config import CFG, DEVICE, seed_everything
from src.dataset import (
    AugmentedDataset,
    build_all_cache,
    build_fold_dataloaders,
    build_test_data,
    build_val_loader,
    get_deterministic_transforms,
    get_fold_data,
    get_val_transforms,
    setup_data,
)
import src.dataset as _ds
from src.models import create_model, get_loss_fn, get_optimizer, get_scheduler
from src.utils import (
    _all_fold_checkpoints_ready,
    collect_probabilities,
    ensure_dirs,
    find_optimal_threshold,
    generate_submission,
    load_checkpoint,
    load_resume_checkpoint,
    mixup_batch,
    save_checkpoint,
    save_resume_checkpoint,
    save_training_metadata,
    tta_collect_probabilities,
    tta_ensemble_predict,
    validate,
)

BACKBONE = "convnext"

# ============================================================
# TRAINING LOOP
# ============================================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
) -> float:
    """Train for one epoch with Mixup regularization. Returns average loss."""
    model.train()
    running_loss = 0.0
    n_samples    = 0
    alpha        = CFG["mixup_alpha"]

    for step, batch in enumerate(loader):
        images = batch["image"].to(DEVICE, non_blocking=True)
        labels = batch["label"].float().to(DEVICE, non_blocking=True)

        if alpha > 0:
            images, labels = mixup_batch(images, labels, alpha)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images).squeeze(1)
            loss   = loss_fn(logits, labels)

        if torch.isnan(loss):
            print(f"  WARNING: NaN loss at step {step+1}, skipping update")
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        n_samples    += images.size(0)

        if (step + 1) % 100 == 0:
            print(f"  Epoch {epoch+1} | Step {step+1}/{len(loader)} | "
                  f"Loss: {running_loss / n_samples:.4f}")

    return running_loss / n_samples


def run_fold_training(
    fold: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    resume: bool = True,
) -> dict:
    """
    Train ConvNeXtV2-B for one fold.

    Saves best checkpoint by validation F1. Supports Colab resume via
    resume_{backbone}_fold{fold}.pth (overwrites each epoch).

    Returns dict with best_metrics, best_f1, net_train_time, total_time.
    """
    print(f"\n{'='*60}")
    print(f"  FOLD {fold}/{CFG['n_folds']} — {CFG['backbones'][BACKBONE]}")
    print(f"{'='*60}\n")

    seed_everything(CFG["seed"] + fold)   # different seed per fold for diversity

    model     = create_model(BACKBONE)
    loss_fn   = get_loss_fn()
    optimizer = get_optimizer(model)
    scheduler = get_scheduler(optimizer)
    scaler    = torch.amp.GradScaler("cuda")

    start_epoch       = 0
    best_f1           = 0.0
    best_metrics      = {}
    best_ckpt_path    = ""
    net_train_time    = 0.0
    epochs_no_improve = 0

    if resume:
        ckpt = load_resume_checkpoint(BACKBONE, fold)
        if ckpt is not None:
            already_done = (
                ckpt["epoch"] + 1 >= CFG["epochs"]
                or ckpt.get("training_complete", False)
            )
            if already_done:
                reason = ("early stopping" if ckpt.get("training_complete", False)
                          else f"{ckpt['epoch']+1}/{CFG['epochs']} epochs")
                print(f"  Fold {fold} already complete ({reason}). Skipping.")
                return {
                    "best_metrics":   ckpt["best_metrics"],
                    "best_f1":        ckpt["best_f1"],
                    "net_train_time": ckpt["net_train_time"],
                    "total_time":     0.0,
                }
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch       = ckpt["epoch"] + 1
            best_f1           = ckpt["best_f1"]
            best_metrics      = ckpt["best_metrics"]
            best_ckpt_path    = ckpt["best_ckpt_path"]
            net_train_time    = ckpt["net_train_time"]
            epochs_no_improve = ckpt.get("epochs_no_improve", 0)
            print(f"  Resuming fold {fold} from epoch {start_epoch+1}/{CFG['epochs']} "
                  f"(no-improve: {epochs_no_improve})")

    writer      = SummaryWriter(log_dir=os.path.join(CFG["tb_log_dir"], f"fold_{fold}"))
    train_start = time.time()
    patience    = CFG["early_stopping_patience"]

    for epoch in range(start_epoch, CFG["epochs"]):
        t0         = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, epoch)
        scheduler.step()
        net_train_time += time.time() - t0

        current_lr    = optimizer.param_groups[-1]["lr"]
        metrics       = validate(model, val_loader, loss_fn)
        epoch_elapsed = time.time() - t0

        writer.add_scalar("Loss/train",            train_loss,          epoch)
        writer.add_scalar("Loss/val",              metrics["val_loss"], epoch)
        writer.add_scalar("LR",                    current_lr,          epoch)
        for m in ["accuracy", "precision", "recall", "f1", "auc_roc", "specificity"]:
            writer.add_scalar(f"Metrics/{m}", metrics[m], epoch)

        print(f"\nFold {fold} | Ep {epoch+1}/{CFG['epochs']} ({epoch_elapsed:.0f}s) | "
              f"LR: {current_lr:.2e}")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {metrics['val_loss']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f} | "
              f"Precision: {metrics['precision']:.4f} | "
              f"Recall: {metrics['recall']:.4f} | "
              f"F1: {metrics['f1']:.4f}")
        print(f"  AUC-ROC: {metrics['auc_roc']:.4f} | "
              f"Specificity: {metrics['specificity']:.4f}")

        if metrics["f1"] > best_f1:
            prev_f1            = best_f1
            best_f1            = metrics["f1"]
            best_metrics       = metrics.copy()
            epochs_no_improve  = 0
            if best_ckpt_path and os.path.exists(best_ckpt_path):
                os.remove(best_ckpt_path)
            best_ckpt_path = save_checkpoint(model, BACKBONE, metrics, epoch, fold)
            print(f"  >>> F1 improved {prev_f1:.4f} → {best_f1:.4f}. Saved: {best_ckpt_path}")
        else:
            epochs_no_improve += 1
            print(f"  --- No F1 improvement (best: {best_f1:.4f}) "
                  f"[{epochs_no_improve}/{patience}]")

        save_resume_checkpoint(
            BACKBONE, fold, epoch, model, optimizer, scheduler, scaler,
            best_f1, best_metrics, best_ckpt_path, net_train_time,
            epochs_no_improve=epochs_no_improve,
        )

        if epochs_no_improve >= patience:
            print(f"\n  Early stopping: {patience} epochs without F1 improvement.")
            save_resume_checkpoint(
                BACKBONE, fold, epoch, model, optimizer, scheduler, scaler,
                best_f1, best_metrics, best_ckpt_path, net_train_time,
                epochs_no_improve=epochs_no_improve, training_complete=True,
            )
            break

    total_time = time.time() - train_start
    writer.close()
    del model, optimizer, scaler, loss_fn
    gc.collect()
    torch.cuda.empty_cache()

    h = int(total_time//3600); m = int((total_time%3600)//60); s = int(total_time%60)
    print(f"\n  Fold {fold} done — best F1={best_f1:.4f} | "
          f"net={net_train_time:.0f}s | total={h:02d}h{m:02d}m{s:02d}s")

    return {
        "best_metrics":   best_metrics,
        "best_f1":        best_f1,
        "net_train_time": net_train_time,
        "total_time":     total_time,
    }


# ============================================================
# POST-TRAINING: PER-FOLD ANALYSIS
# ============================================================


def evaluate_fold(fold: int, val_dicts: list) -> tuple:
    """
    Full evaluation for one fold (threshold sweep + confusion matrix).
    Returns (model, opt_threshold, best_f1, probs, labels).
    """
    print(f"\n{'='*60}")
    print(f"  Post-training analysis: Fold {fold}")
    print(f"{'='*60}")

    model, _   = load_checkpoint(BACKBONE, fold)
    val_loader = build_val_loader(val_dicts)
    probs, labels = collect_probabilities(model, val_loader)

    n_pos = (probs >= 0.5).sum()
    print(f"\nPredictions at t=0.5: {n_pos} positive / {len(probs)-n_pos} negative")
    print(f"Ground truth:         {labels.sum()} positive / {(labels==0).sum()} negative")

    best_t, best_metrics = find_optimal_threshold(probs, labels)

    preds = (probs >= best_t).astype(int)
    tp = ((preds==1)&(labels==1)).sum(); fp = ((preds==1)&(labels==0)).sum()
    fn = ((preds==0)&(labels==1)).sum(); tn = ((preds==0)&(labels==0)).sum()

    print(f"\nConfusion matrix (t={best_t:.2f}):")
    print(f"              Predicted Neg  Predicted Pos")
    print(f"  Actual Neg    {tn:>8}       {fp:>8}")
    print(f"  Actual Pos    {fn:>8}       {tp:>8}")
    print(f"\n  False Negatives (missed nodules): {fn}")
    print(f"  False Positives (false alarms):   {fp}")

    return model, best_t, best_metrics["f1"], probs, labels


# ============================================================
# INFERENCE BENCHMARK
# ============================================================


@torch.no_grad()
def measure_inference_time(
    models: list,
    sample_data: list,
    n_warmup: int = 5,
    n_runs:   int = 50,
) -> float:
    """
    Benchmark average inference time per image (ms) for the full
    5-fold TTA ensemble (preprocessing CPU + GPU inference).
    Returns total average ms per image.
    """
    from src.utils import _build_tta_batches

    print("\n" + "=" * 60)
    print("  INFERENCE TIME BENCHMARK")
    print("=" * 60)

    n_tta    = 1 + int(CFG["tta_hflip"]) + len(CFG["tta_angles"])
    n_models = len(models)

    det_transforms = get_deterministic_transforms()

    # Preprocessing time (CPU)
    raw_dict      = {"image": sample_data[0]["image"], "label": sample_data[0]["label"]}
    preproc_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _  = det_transforms(raw_dict)
        preproc_times.append((time.perf_counter() - t0) * 1000)
    avg_preproc = np.mean(preproc_times)

    # GPU inference time (TTA × n_models)
    bench_base = CacheDataset(data=sample_data[:1], transform=det_transforms, cache_rate=1.0)
    ds         = AugmentedDataset(bench_base, get_val_transforms())
    img_tensor = ds[0]["image"].unsqueeze(0).to(DEVICE)

    for model in models:
        model.eval()

    for _ in range(n_warmup):
        for aug in _build_tta_batches(img_tensor):
            for model in models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(aug)
    torch.cuda.synchronize()

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt   = torch.cuda.Event(enable_timing=True)
    gpu_times = []

    for _ in range(n_runs):
        start_evt.record()
        for aug in _build_tta_batches(img_tensor):
            for model in models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(aug)
        end_evt.record()
        torch.cuda.synchronize()
        gpu_times.append(start_evt.elapsed_time(end_evt))

    avg_gpu = np.mean(gpu_times)
    std_gpu = np.std(gpu_times)
    total   = avg_preproc + avg_gpu

    print(f"\n  Benchmark config:")
    print(f"    Models in ensemble  : {n_models} folds")
    print(f"    TTA passes/model    : {n_tta}")
    print(f"    Total forward passes: {n_models * n_tta}")
    print(f"    Warmup runs: {n_warmup} | Timed runs: {n_runs}")
    print(f"\n  Results (per single image):")
    print(f"    Preprocessing (CPU):  {avg_preproc:>8.2f} ms")
    print(f"    GPU inference (TTA):  {avg_gpu:>8.2f} ms  (+/-{std_gpu:.2f})")
    print(f"    ─────────────────────────────────")
    print(f"    TOTAL:                {total:>8.2f} ms/image")
    print(f"\n  Hardware: {torch.cuda.get_device_name(0)}")

    return total


# ============================================================
# CHALLENGE SUMMARY
# ============================================================


def print_challenge_summary(
    fold_results: list,
    oof_metrics: dict,
    ens_threshold: float,
    tta_metrics: dict,
    inference_ms: float,
) -> None:
    """Print complete summary matching the challenge submission report format."""
    gpu_name  = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_mem   = (torch.cuda.get_device_properties(0).total_memory / (1024**3)
                 if torch.cuda.is_available() else 0)
    total_net  = sum(r["net_train_time"] for r in fold_results)
    total_wall = sum(r["total_time"]     for r in fold_results)
    avg_f1     = np.mean([r["best_f1"]   for r in fold_results])
    n_tta      = 1 + int(CFG["tta_hflip"]) + len(CFG["tta_angles"])

    _tmp      = create_model(BACKBONE)
    _m        = _tmp._orig_mod if hasattr(_tmp, "_orig_mod") else _tmp
    n_params  = sum(p.numel() for p in _m.parameters())
    del _tmp

    print("\n" + "=" * 60)
    print("  CHALLENGE SUBMISSION SUMMARY")
    print("=" * 60)
    print(f"\n  Hardware:")
    print(f"    GPU: {gpu_name} ({gpu_mem:.0f} GB)")
    print(f"    Mixed Precision: AMP (bfloat16)")
    print(f"\n  Model: {CFG['backbones'][BACKBONE]}")
    print(f"    Parameters per fold  : {n_params:,}")
    print(f"    Total (5 folds ens.) : {n_params * CFG['n_folds']:,}")
    print(f"\n  Loss function: BCEWithLogitsLoss(pos_weight=2.0)")
    print(f"  Class balancing: WeightedRandomSampler (50/50) + Mixup (alpha={CFG['mixup_alpha']})")
    print(f"\n  Training: {CFG['n_folds']}-fold CV")
    print(f"    Backbone   : {BACKBONE} ({CFG['backbones'][BACKBONE]})")
    print(f"    Epochs     : {CFG['epochs']} (patience={CFG['early_stopping_patience']})")
    print(f"    Batch size : {CFG['batch_size']}")
    print(f"    Optimizer  : AdamW (LLRD decay={CFG['llrd_decay']})")
    print(f"    Scheduler  : LinearWarmup({CFG['warmup_epochs']}ep) + CosineAnnealing")
    print(f"\n  Per-fold results:")
    for i, r in enumerate(fold_results, 1):
        h = int(r["total_time"]//3600); m = int((r["total_time"]%3600)//60)
        print(f"    Fold {i}: F1={r['best_f1']:.4f}  "
              f"[net={r['net_train_time']:.0f}s | total={h:02d}h{m:02d}m]")
    print(f"    ─────────────────────────────────────────")
    print(f"    Avg fold F1       : {avg_f1:.4f}")
    print(f"    Net training time : {total_net:.0f}s ({total_net/3600:.1f}h)")
    print(f"    Total time        : {total_wall:.0f}s ({total_wall/3600:.1f}h)")
    print(f"\n  Inference (5-fold ensemble + TTA):")
    print(f"    TTA passes/model : {n_tta}  "
          f"(identity + hflip + rotations {CFG['tta_angles']})")
    print(f"    Total fwd passes : {CFG['n_folds'] * n_tta} per image")
    print(f"    Time per image   : {inference_ms:.2f} ms")
    print(f"    Threshold        : {ens_threshold:.2f}")
    print(f"\n  OOF Validation results (no TTA, threshold={ens_threshold:.2f}):")
    print(f"    [Official]  Accuracy   : {oof_metrics['accuracy']:.4f}")
    print(f"    [Official]  Precision  : {oof_metrics['precision']:.4f}")
    print(f"    [Official]  Recall     : {oof_metrics['recall']:.4f}")
    print(f"    [Official]  F1         : {oof_metrics['f1']:.4f}")
    print(f"    [Report]    AUC-ROC    : {oof_metrics.get('auc_roc', 0):.4f}")
    print(f"    [Report]    Specificity: {oof_metrics.get('specificity', 0):.4f}")
    print(f"\n  TTA Ensemble validation results (threshold={ens_threshold:.2f}):")
    print(f"    [Official]  Accuracy   : {tta_metrics['accuracy']:.4f}")
    print(f"    [Official]  Precision  : {tta_metrics['precision']:.4f}")
    print(f"    [Official]  Recall     : {tta_metrics['recall']:.4f}")
    print(f"    [Official]  F1         : {tta_metrics['f1']:.4f}")
    print(f"    [Report]    AUC-ROC    : {tta_metrics.get('auc_roc', 0):.4f}")
    print(f"    [Report]    Specificity: {tta_metrics.get('specificity', 0):.4f}")
    print(f"\n{'='*60}")


# ============================================================
# END-TO-END ORCHESTRATION
# ============================================================


def run_full_pipeline():
    """
    Complete pipeline:
      Phase 1 : Cache all images once → train 5 folds
      Phase 2 : Per-fold post-training analysis (threshold sweep + confusion matrix)
      Phase 3 : OOF ensemble evaluation (no TTA) → optimal threshold
      Phase 4 : TTA ensemble evaluation (fold 1 val set)
      Phase 5 : Inference time benchmark
      Phase 6 : Challenge submission summary + save metadata
    """
    # ── Phase 1: Training ────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  PHASE 1: TRAINING — {CFG['n_folds']}-fold CV — {CFG['backbones'][BACKBONE]}")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  CACHING ALL IMAGES IN RAM (one-time cost, reused for all folds)")
    print("=" * 60)
    all_base = build_all_cache(_ds.DF)

    fold_results  = []
    fold_val_info = []   # list of val_dicts per fold — kept for evaluation phases

    for fold, (train_idx, val_idx) in enumerate(_ds.SPLITS, start=1):
        print(f"\n{'#'*60}")
        print(f"  Fold {fold}/{CFG['n_folds']}")
        print(f"{'#'*60}")

        train_dicts, val_dicts, train_pos, val_pos = get_fold_data(
            _ds.DF, train_idx, val_idx,
        )
        fold_val_info.append(val_dicts)

        train_loader, val_loader = build_fold_dataloaders(
            all_base, train_dicts, val_dicts, train_pos, val_pos,
        )

        result = run_fold_training(fold, train_loader, val_loader)
        fold_results.append(result)

        del train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    if not _all_fold_checkpoints_ready(BACKBONE):
        missing = [f for f in range(1, CFG["n_folds"]+1)
                   if not list(Path(CFG["models_dir"]).glob(
                       f"best_{BACKBONE}_fold{f}_*.pth"))]
        print(f"\nMissing fold checkpoints: {missing}. Re-run to complete training.")
        return fold_results, None

    # ── Phase 2: Per-fold post-training analysis ─────────────────
    # probs/labels captured here are reused in Phase 3 — no double inference.
    print("\n" + "=" * 60)
    print("  PHASE 2: PER-FOLD POST-TRAINING ANALYSIS")
    print("=" * 60)

    fold_models    = []
    oof_probs_all  = []
    oof_labels_all = []

    for fold, val_dicts in enumerate(fold_val_info, start=1):
        model, _, _, probs, labels = evaluate_fold(fold, val_dicts)
        fold_models.append(model)
        oof_probs_all.append(probs)
        oof_labels_all.append(labels)

    # ── Phase 3: OOF ensemble evaluation (no TTA) ────────────────
    print("\n" + "=" * 60)
    print("  PHASE 3: OOF ENSEMBLE EVALUATION (no TTA)")
    print("=" * 60)

    oof_probs  = np.concatenate(oof_probs_all)
    oof_labels = np.concatenate(oof_labels_all)

    print("\n--- OOF threshold optimization ---")
    ens_threshold, oof_metrics = find_optimal_threshold(oof_probs, oof_labels)
    print(f"\n  OOF RESULTS (no TTA):")
    for k in ["accuracy", "precision", "recall", "f1"]:
        print(f"    {k:10s}: {oof_metrics[k]:.4f}")
    print(f"    Threshold: {ens_threshold:.2f}")

    # ── Phase 4: TTA ensemble evaluation ─────────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 4: TTA ENSEMBLE EVALUATION (fold 1 val set)")
    print("=" * 60)

    val_loader_tta        = build_val_loader(fold_val_info[0])
    tta_probs, tta_labels = tta_collect_probabilities(fold_models, val_loader_tta)

    print("\n--- TTA threshold optimization ---")
    _, tta_metrics = find_optimal_threshold(tta_probs, tta_labels)
    print(f"\n  TTA ENSEMBLE RESULTS:")
    for k in ["accuracy", "precision", "recall", "f1"]:
        print(f"    {k:10s}: {tta_metrics[k]:.4f}")

    save_training_metadata(ens_threshold, oof_metrics)

    # ── Phase 5: Inference time benchmark ────────────────────────
    inference_ms = measure_inference_time(fold_models, fold_val_info[0])

    # ── Phase 6: Challenge summary ────────────────────────────────
    print_challenge_summary(
        fold_results, oof_metrics, ens_threshold, tta_metrics, inference_ms,
    )

    return fold_models, ens_threshold


def run_submission(test_dir: str, models: list, threshold: float) -> None:
    """Generate submission CSV on the test set using 5-fold TTA ensemble."""
    print("\n" + "=" * 60)
    print("  SUBMISSION GENERATION")
    print("=" * 60)

    test_dicts  = build_test_data(test_dir)
    test_base   = CacheDataset(
        data=test_dicts, transform=get_deterministic_transforms(),
        cache_rate=1.0, num_workers=CFG["num_workers"],
    )
    test_ds     = AugmentedDataset(test_base, get_val_transforms())
    test_loader = DataLoader(
        test_ds, batch_size=CFG["batch_size"] * 2, shuffle=False,
        num_workers=CFG["num_workers"], pin_memory=True,
    )

    probs     = tta_ensemble_predict(models, test_loader)
    filenames = [Path(d["image"]).name for d in test_dicts]
    output    = os.path.join(CFG["outputs_dir"], "submission_classification.csv")
    generate_submission(filenames, probs, threshold, output)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        print("Google Drive mounted.")
    except Exception:
        print("Drive already mounted or not on Colab — skipping.")

    ensure_dirs()
    setup_data()
    run_full_pipeline()
