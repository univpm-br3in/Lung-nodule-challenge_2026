# LungGuard 2026 — Task 2: Nodule Localization — Training Pipeline (5-Fold CV)
#
# Run from task_2/ directory:
#     python train_pipeline.py
#
# Output:
#     models/fold_{1-5}.pth          — best checkpoint per fold (lowest val_mde_all)
#     logs/tensorboard/fold_{k}/     — TensorBoard logs per fold
#     models/training_metadata.json  — best thresholds per fold + median

import gc
import json
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.config import CFG, DEVICE, seed_everything
from src.dataset import load_dataframe, get_kfold_data, LocalizationDataset
from src.model import build_model, CenterNetFocalLoss
from src.utils import load_checkpoint, tta_predict, extract_peaks, save_checkpoint, hungarian_match

# ── Setup ─────────────────────────────────────────────────────────────────────

for d in [CFG["models_dir"], CFG["logs_dir"], CFG["outputs_dir"], CFG["tb_log_dir"]]:
    os.makedirs(d, exist_ok=True)

seed_everything(CFG["seed"])

# ── Data ──────────────────────────────────────────────────────────────────────

df           = load_dataframe()
kfold_splits = get_kfold_data(df)

# ── Model summary (printed once before fold loop) ─────────────────────────────

_tmp          = build_model(load_backbone_weights=False)
_m            = _tmp._orig_mod if hasattr(_tmp, "_orig_mod") else _tmp
_total        = sum(p.numel() for p in _m.parameters())
_dec_params   = sum(p.numel() for p in _m.decoder.parameters())
_enc_unfrozen = sum(p.numel() for p in _m.encoder.parameters() if p.requires_grad)
_size_mb      = sum(p.numel() * p.element_size() for p in _m.parameters()) / 1e6
del _tmp

print(f"\n{'='*60}")
print(f"Model: {CFG['backbone']}")
print(f"  Total parameters    : {_total:>15,}")
print(f"  FPN Decoder         : {_dec_params:>15,}  [lr={CFG['lr']:.0e}]")
print(f"  Encoder unfrozen    : {_enc_unfrozen:>15,}  [lr={CFG['encoder_lr']:.0e}]")
print(f"  Encoder frozen      : {_total - _dec_params - _enc_unfrozen:>15,}")
print(f"  Memory (float32)    : {_size_mb:>12.1f} MB")
print(f"{'='*60}")
print(f"\nLoss: CornerNet Focal Loss (alpha=2, beta=4, pos_threshold=0.3)")
print(f"Validation: Hungarian matching + grid search | threshold_grid={CFG['threshold_grid']}")
print(f"\nTraining: {CFG['n_folds']}-fold CV | {CFG['epochs']} epochs | "
      f"batch={CFG['batch_size']} | patience={CFG['early_stopping_patience']}\n")

# ── LR schedule (same shape for all folds) ────────────────────────────────────

def lr_lambda(epoch: int) -> float:
    if epoch < CFG["warmup_epochs"]:
        return (epoch + 1) / CFG["warmup_epochs"]
    t = (epoch - CFG["warmup_epochs"]) / max(1, CFG["epochs"] - CFG["warmup_epochs"])
    return 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * t)).item())

# ── K-Fold training loop ───────────────────────────────────────────────────────

t_total_start     = time.time()
fold_results      = []
fold_best_thresholds = []

for fold, (train_df, val_df) in enumerate(kfold_splits, start=1):
    print(f"\n{'─'*60}")
    print(f"FOLD {fold}/{CFG['n_folds']}  —  train={len(train_df)}  val={len(val_df)}")
    print(f"{'─'*60}")

    seed_everything(CFG["seed"])

    train_loader = DataLoader(
        LocalizationDataset(train_df, augment=True),
        batch_size=CFG["batch_size"], shuffle=True,
        num_workers=CFG["dataloader_workers"], pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        LocalizationDataset(val_df, augment=False),
        batch_size=CFG["batch_size"], shuffle=False,
        num_workers=CFG["dataloader_workers"], pin_memory=True,
    )

    model     = build_model(load_backbone_weights=True)
    criterion = CenterNetFocalLoss(alpha=2.0, beta=4.0, pos_threshold=0.3)
    trainable = [p for p in model.parameters() if p.requires_grad]

    _enc_params  = [p for p in model.encoder.parameters() if p.requires_grad]
    param_groups = [{"params": list(model.decoder.parameters()), "lr": CFG["lr"]}]
    if _enc_params:
        param_groups.append({"params": _enc_params, "lr": CFG["encoder_lr"]})
    optimizer = optim.AdamW(param_groups, weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    writer    = SummaryWriter(log_dir=os.path.join(CFG["tb_log_dir"], f"fold_{fold}"))

    best_mde_all     = float("inf")
    best_epoch       = 0
    best_thresh_fold = CFG["threshold_grid"][0]
    patience_counter = 0
    ckpt_path        = os.path.join(CFG["models_dir"], f"fold_{fold}.pth")
    t_fold_start     = time.time()

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            images   = batch["image"].to(DEVICE, non_blocking=True)
            heatmaps = batch["heatmap"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), heatmaps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        scheduler.step()

        # ── Validate — collect per-image results ──────────────────────────────
        model.eval()
        val_loss    = 0.0
        val_results = []   # list of (heatmap_np, scale, pad_x, pad_y, annotations)

        with torch.no_grad():
            for batch in val_loader:
                images   = batch["image"].to(DEVICE, non_blocking=True)
                heatmaps = batch["heatmap"].to(DEVICE, non_blocking=True)
                pred_hms = model(images)
                val_loss += criterion(pred_hms, heatmaps).item()

                for b in range(len(batch["file_name"])):
                    hm    = pred_hms[b, 0].cpu().numpy()
                    scale = float(batch["scale"][b])
                    pad_x = int(batch["pad_x"][b])
                    pad_y = int(batch["pad_y"][b])
                    fname = batch["file_name"][b]
                    anns  = val_df[val_df["file_name"] == fname].iloc[0]["annotations"]
                    val_results.append((hm, scale, pad_x, pad_y, anns))

        val_loss /= len(val_loader)

        # ── Grid search on threshold (CPU, fast) ─────────────────────────────
        best_mde_all_ep   = float("inf")
        best_thresh_ep    = CFG["threshold_grid"][0]

        for thresh in CFG["threshold_grid"]:
            all_dists, total_missed, total_fp, n_gt = [], 0, 0, 0
            for hm, scale, pad_x, pad_y, anns in val_results:
                peaks  = extract_peaks(hm, scale, pad_x, pad_y, threshold_abs=thresh)
                dists, missed, fp = hungarian_match(peaks, anns, CFG["match_distance_px"])
                all_dists.extend(dists)
                total_missed += missed
                total_fp     += fp
                n_gt         += len(anns)
            # MDE_all penalises missed detections with max_dist penalty
            mde_all = (sum(all_dists) + CFG["match_distance_px"] * total_missed) / max(n_gt, 1)
            if mde_all < best_mde_all_ep:
                best_mde_all_ep = mde_all
                best_thresh_ep  = thresh

        # ── Metrics at best threshold ─────────────────────────────────────────
        all_dists, total_missed, total_fp, n_gt = [], 0, 0, 0
        for hm, scale, pad_x, pad_y, anns in val_results:
            peaks  = extract_peaks(hm, scale, pad_x, pad_y, threshold_abs=best_thresh_ep)
            dists, missed, fp = hungarian_match(peaks, anns, CFG["match_distance_px"])
            all_dists.extend(dists)
            total_missed += missed
            total_fp     += fp
            n_gt         += len(anns)

        n_matched       = n_gt - total_missed
        val_mde_all     = best_mde_all_ep
        val_mde_matched = float(np.mean(all_dists)) if all_dists else float("inf")
        found_rate      = n_matched / max(n_gt, 1)

        # ── Wide threshold metrics ────────────────────────────────────────────
        all_dists_w, total_missed_w, _, n_gt_w = [], 0, 0, 0
        for hm, scale, pad_x, pad_y, anns in val_results:
            peaks  = extract_peaks(hm, scale, pad_x, pad_y, threshold_abs=best_thresh_ep)
            dists_w, missed_w, _ = hungarian_match(peaks, anns, CFG["match_distance_px_wide"])
            all_dists_w.extend(dists_w)
            total_missed_w += missed_w
            n_gt_w         += len(anns)
        n_matched_wide = n_gt_w - total_missed_w

        lr_now = optimizer.param_groups[0]["lr"]

        print(f"Ep {epoch:3d}/{CFG['epochs']}  train={train_loss:.5f}  val_loss={val_loss:.5f}")
        print(f"  [thresh={best_thresh_ep:.2f}]  MDE_all={val_mde_all:.1f}px  "
              f"MDE_matched={val_mde_matched:.1f}px")
        print(f"  found={n_matched}/{n_gt} ({found_rate*100:.0f}%)  FP={total_fp}  |  "
              f"found_wide={n_matched_wide}/{n_gt_w} ({n_matched_wide/max(n_gt_w,1)*100:.0f}%)  "
              f"lr={lr_now:.1e}  [{time.time()-t0:.0f}s]")

        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalar("MDE_all_px",     val_mde_all,     epoch)
        writer.add_scalar("MDE_matched_px", val_mde_matched, epoch)
        writer.add_scalar("found_rate",     found_rate,      epoch)
        writer.add_scalar("best_thresh",    best_thresh_ep,  epoch)
        writer.add_scalar("n_fp",           total_fp,        epoch)
        writer.add_scalar("lr",             lr_now,          epoch)

        if val_mde_all < best_mde_all:
            best_mde_all     = val_mde_all
            best_epoch       = epoch
            best_thresh_fold = best_thresh_ep
            patience_counter = 0
            save_checkpoint(model, epoch, val_mde_all, ckpt_path)
            print(f"  ✓ Best MDE_all saved ({val_mde_all:.1f}px @ thresh={best_thresh_ep:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= CFG["early_stopping_patience"]:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    writer.close()

    elapsed_fold = time.time() - t_fold_start
    hf, mf, sf  = int(elapsed_fold//3600), int((elapsed_fold%3600)//60), int(elapsed_fold%60)
    print(f"\nFold {fold} done — best_mde_all={best_mde_all:.1f}px  "
          f"ep={best_epoch}  thresh={best_thresh_fold:.2f}  "
          f"[{hf:02d}h {mf:02d}m {sf:02d}s]")
    fold_results.append({
        "fold":           fold,
        "best_mde_all":   best_mde_all,
        "best_epoch":     best_epoch,
        "best_threshold": best_thresh_fold,
        "elapsed":        elapsed_fold,
    })
    fold_best_thresholds.append(best_thresh_fold)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

# ── Save training metadata ─────────────────────────────────────────────────────

median_thresh = float(np.median(fold_best_thresholds))
metadata = {
    "fold_best_thresholds":  fold_best_thresholds,
    "median_best_threshold": median_thresh,
}
meta_path = os.path.join(CFG["models_dir"], "training_metadata.json")
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"\nMetadata saved: {meta_path}")
print(f"  fold_best_thresholds : {fold_best_thresholds}")
print(f"  median_best_threshold: {median_thresh}")

# ── Inference time benchmark (fold 1 model, single-model timing) ───────────────

def _benchmark_inference(n_warmup: int = 5, n_runs: int = 20) -> None:
    import cv2 as _cv2
    from src.dataset import preprocess_image

    _model = build_model(load_backbone_weights=False)
    load_checkpoint(_model, os.path.join(CFG["models_dir"], "fold_1.pth"))
    _model.eval()

    _img = _cv2.imread(kfold_splits[0][1].iloc[0]["image_path"], _cv2.IMREAD_UNCHANGED)

    preproc_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        preprocess_image(_img, CFG["image_size"])
        preproc_times.append((time.perf_counter() - t0) * 1000)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt   = torch.cuda.Event(enable_timing=True)
    for _ in range(n_warmup):
        tta_predict(_model, _img)
    torch.cuda.synchronize()

    gpu_times = []
    for _ in range(n_runs):
        start_evt.record()
        hm, sc, px, py = tta_predict(_model, _img)
        end_evt.record()
        torch.cuda.synchronize()
        gpu_times.append(start_evt.elapsed_time(end_evt))

    peak_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        extract_peaks(hm, sc, px, py)
        peak_times.append((time.perf_counter() - t0) * 1000)

    avg_preproc = float(np.mean(preproc_times))
    avg_gpu     = float(np.mean(gpu_times))
    std_gpu     = float(np.std(gpu_times))
    avg_peak    = float(np.mean(peak_times))
    total_1     = avg_preproc + avg_gpu + avg_peak

    print(f"\n  Inference time benchmark ({n_runs} runs, fold 1 model):")
    print(f"    Preprocessing (CPU):  {avg_preproc:>8.2f} ms")
    print(f"    TTA inference (GPU):  {avg_gpu:>8.2f} ms  (+/-{std_gpu:.2f})")
    print(f"    Peak extraction(CPU): {avg_peak:>8.2f} ms")
    print(f"    ─────────────────────────────────────────")
    print(f"    TOTAL (1 model):      {total_1:>8.2f} ms/image")
    print(f"    TOTAL (5-fold ens.):  {total_1 * CFG['n_folds']:>8.2f} ms/image")
    print(f"\n  Hardware: {torch.cuda.get_device_name(0)}")

    del _model


_benchmark_inference()

# ── Final summary ──────────────────────────────────────────────────────────────

elapsed = time.time() - t_total_start
h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
gpu_mem  = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0

print(f"\n{'='*60}")
print(f"5-Fold training complete.")
for r in fold_results:
    fm, fs = int(r["elapsed"] // 60), int(r["elapsed"] % 60)
    print(f"  Fold {r['fold']}: mde_all={r['best_mde_all']:>7.1f}px  "
          f"thresh={r['best_threshold']:.2f}  ep={r['best_epoch']:>3}  [{fm:02d}m {fs:02d}s]")
print(f"  {'─'*44}")
print(f"  Avg MDE_all         : {np.mean([r['best_mde_all'] for r in fold_results]):>7.1f}px")
print(f"  Median threshold    : {median_thresh:.2f}")
print(f"  Total training time : {h:02d}h {m:02d}m {s:02d}s")
print(f"\n  Hardware:")
print(f"    GPU: {gpu_name} ({gpu_mem:.0f} GB)")
print(f"    Precision: float32")
print(f"{'='*60}")
