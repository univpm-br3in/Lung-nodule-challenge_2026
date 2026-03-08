# LungGuard 2026 — Task 2: Nodule Localization — Inference (5-Fold Ensemble)
#
# Run from task_2/ directory:
#     python predict.py --test_dir /path/to/test/images --output_dir /path/to/output/
#
# Output: <output_dir>/localization_test_results.csv  (file_name;x;y;confidence)

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from src.config import CFG
from src.model import build_model
from src.utils import load_checkpoint, ensemble_tta_predict, extract_peaks, write_submission

# ── Args ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--test_dir",  type=str, required=True)
parser.add_argument("--ckpt_dir",  type=str, default=CFG["models_dir"])
parser.add_argument("--output_dir", type=str, default=CFG["outputs_dir"],
                    help="Directory where localization_test_results.csv will be saved. Default: outputs/")
args = parser.parse_args()

# ── Load peak threshold from training metadata ─────────────────────────────────

peak_threshold = CFG["peak_threshold_abs"]   # fallback default
meta_path = os.path.join(args.ckpt_dir, "training_metadata.json")
if os.path.exists(meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    peak_threshold = meta.get("median_best_threshold", peak_threshold)
    print(f"Loaded median_best_threshold={peak_threshold} from {meta_path}")
else:
    print(f"No training_metadata.json found — using default threshold={peak_threshold}")

# ── Load all fold checkpoints ─────────────────────────────────────────────────

ckpt_paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "fold_*.pth")))
if not ckpt_paths:
    raise FileNotFoundError(f"No fold_*.pth checkpoints found in {args.ckpt_dir}")

models = []
for path in ckpt_paths:
    m = build_model(load_backbone_weights=False)
    load_checkpoint(m, path)
    m.eval()
    models.append(m)

_m       = models[0]._orig_mod if hasattr(models[0], "_orig_mod") else models[0]
_total   = sum(p.numel() for p in _m.parameters())
_size_mb = sum(p.numel() * p.element_size() for p in _m.parameters()) / 1e6

print(f"\n{'='*60}")
print(f"Ensemble: {len(models)} fold models loaded from {args.ckpt_dir}")
print(f"  Parameters per model : {_total:>15,}")
print(f"  Total ensemble params: {_total * len(models):>15,}")
print(f"  Memory per model     : {_size_mb:>12.1f} MB")
print(f"  TTA passes per model : {1 + int(CFG['tta_hflip']) + len(CFG['tta_angles'])}")
print(f"  Total forward passes : {len(models) * (1 + int(CFG['tta_hflip']) + len(CFG['tta_angles']))}")
print(f"  Peak threshold       : {peak_threshold}")
print(f"{'='*60}\n")

# ── Inference ─────────────────────────────────────────────────────────────────

image_files = sorted(
    f for f in os.listdir(args.test_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
)
print(f"Test images: {len(image_files)}")

predictions = []
timings_ms  = []
t_start     = time.time()

for fname in image_files:
    img = cv2.imread(os.path.join(args.test_dir, fname), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"  WARNING: cannot read {fname}, skipping.")
        continue

    t0                     = time.time()
    heatmap, scale, px, py = ensemble_tta_predict(models, img)
    peaks                  = extract_peaks(heatmap, scale, px, py, threshold_abs=peak_threshold)
    elapsed_ms             = (time.time() - t0) * 1000
    timings_ms.append(elapsed_ms)

    for x, y, score in peaks:
        predictions.append({"file_name": fname, "x": x, "y": y, "confidence": score})
    print(f"  {fname}  {len(peaks)} peak(s)  [{elapsed_ms:.0f} ms]")

write_submission(predictions, os.path.join(args.output_dir, "localization_test_results.csv"))

# ── Timing summary ────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"Inference summary  ({len(timings_ms)} images, {len(models)}-fold ensemble)")
print(f"  Per-image — mean: {np.mean(timings_ms):.0f} ms  "
      f"min: {np.min(timings_ms):.0f} ms  max: {np.max(timings_ms):.0f} ms")
print(f"  Total time       : {time.time() - t_start:.1f} s")
print(f"{'='*60}")
