# LungGuard 2026 — Task 2: Nodule Localization — Method Summary

**NoduLoCC2026 Challenge — Task 2: Predict (x, y) nodule center coordinates**

---

## Architecture

The system uses a **ConvNeXtV2-B encoder** pre-trained on ImageNet-22k/1k and further fine-tuned on Task 1 (nodule classification), coupled with a **Feature Pyramid Network (FPN) decoder** that produces a 128×128 Gaussian heatmap.

### Encoder — ConvNeXtV2-B
- Source: Task 1 best checkpoint (fold 2, F1 = 0.5604, epoch 31)
- Stages 0–1: frozen
- Stages 2–3: fine-tuned with a reduced learning rate (5×10⁻⁶)

### Decoder — FPN Heatmap Head
```
C4 (1024ch, 16×16) → lateral 1×1 → ×2 upsample ─┐
C3 ( 512ch, 32×32) → lateral 1×1 ─────────────────┤ add → refine 3×3 → ×2 upsample ─┐
C2 ( 256ch, 64×64) → lateral 1×1 ────────────────────────────────────────────────────┤ add → refine 3×3 → ×2 upsample
                                                                                        └── 1×1 conv → sigmoid → (1, 128, 128)
```
Each up-block: `ConvTranspose2d(stride=2) → BatchNorm2d → GELU`.

### Heatmap Target
Each annotated nodule generates a 2D Gaussian centered at its (x, y) position (rescaled to heatmap space). Amplitude = `confidence / 3.0`. Sigma is adaptive: σ = 5 for high-confidence annotations (confidence ≥ 2.0), σ = 8 for low-confidence annotations.

### Image Preprocessing
All images are converted to 8-bit grayscale (16-bit LIDC images are rescaled by ÷256), processed with CLAHE (clip limit = 3.0, tile grid = 8×8) and bilateral filtering, then letterboxed to 512×512 and ImageNet-normalized. Supported input formats: uint8, uint16, grayscale, BGR, RGBA.

---

## Model Size

| Component | Parameters |
|---|---|
| Encoder (ConvNeXtV2-B) — frozen | 2,181,120 |
| Encoder (ConvNeXtV2-B) — unfrozen | 85,511,680 |
| FPN Decoder | 2,868,929 |
| **Total** | **90,561,729** |
| Memory (float32) | 362.2 MB |

---

## Loss Function

**CornerNet/CenterNet Focal Loss** (Law & Deng, 2018), adapted for continuous Gaussian heatmaps:

For each heatmap pixel (x, y), let `p` = ground-truth value, `p̂` = predicted value:

```
if p ≥ 0.3  (positive pixel):   loss = -(1 - p̂)² · log(p̂)
if p < 0.3  (negative pixel):   loss = -(1 - p)⁴ · p̂² · log(1 - p̂)
```

The total loss is the sum over all pixels, divided by N (number of positive pixels):

```
L = -1/N · Σ_{xy} [ pos_loss(x,y) + neg_loss(x,y) ]
```

Parameters: α = 2, β = 4, positive threshold τ = 0.3.
The negative term is down-weighted by `(1 - p)⁴`, suppressing the penalty near Gaussian peaks where the target is high but below τ.

---

## Evaluation Metric

**MDE_all** — Mean Detection Error penalising missed detections:

```
MDE_all = (Σ matched_distances + d_max × n_missed) / n_gt
```

- `matched_distances`: Euclidean distance (px) between each matched predicted peak and its assigned GT annotation
- `d_max` = 118 px — maximum valid match distance (≈ 30 px in 512-px space, scaled to original image resolution); also used as penalty for each missed nodule
- `n_missed`: number of GT nodules with no valid predicted peak within d_max
- `n_gt`: total number of GT annotations

Matching uses the **Hungarian algorithm** (optimal bipartite assignment). A predicted peak is a valid match only if its distance to the assigned annotation is ≤ d_max.

The detection threshold is selected per fold via **grid search** at each validation epoch over {0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50}, minimising MDE_all.

---

## Training

| Setting | Value |
|---|---|
| Cross-validation | 5-fold GroupKFold (patient-aware, no leakage) |
| Epochs (max) | 200 |
| Early stopping patience | 30 epochs (on MDE\_all) |
| Batch size | 16 |
| Optimizer | AdamW |
| Decoder LR | 3×10⁻⁴ |
| Encoder LR (unfrozen stages) | 5×10⁻⁶ |
| LR schedule | Linear warmup (5 epochs) + cosine annealing |
| Weight decay | 1×10⁻⁴ |
| Gradient clipping | max norm = 1.0 |

### Training Augmentation
Random horizontal flip (50%), random rotation ±15° (50%), brightness/contrast shifts, Gaussian noise. Coordinates updated jointly with the image.

### Checkpoint selection
Best checkpoint per fold = lowest MDE\_all on the validation set.

---

## Inference

### Test-Time Augmentation (TTA)
4 passes per model: identity, horizontal flip, +10° rotation, −10° rotation. Heatmaps are averaged after inverse-transforming each augmented prediction back to the original orientation.

### Peak Extraction
`skimage.peak_local_max` with a soft-argmax refinement in a local (2σ+1)² window for sub-pixel precision. All peaks above the detection threshold are reported as (x, y) coordinates in original image pixel space (one row per detected nodule).

### Ensemble
5-fold ensemble: TTA heatmaps from all 5 fold models are averaged before peak extraction.

---

## Hardware & Timing

| | |
|---|---|
| **GPU** | NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM) |
| **Precision** | float32 |

### Training

| Fold | Epochs | Time |
|------|--------|------|
| 1 | 29 | 3 min 57 s |
| 2 | 101 | 8 min 39 s |
| 3 | 21 | 3 min 33 s |
| 4 | 16 | 2 min 56 s |
| 5 | 21 | 3 min 23 s |
| **Total (5-fold CV)** | **188** | **22 min 47 s** |

Average per epoch: ~7 s · Average per training image per epoch: ~90 ms (≈ 7 s / 75 training images per fold).

### Inference (per image)

| Step | Time |
|---|---|
| Preprocessing (CLAHE + letterbox + normalize) | ~9 ms |
| TTA + GPU forward pass (×4 augmentations, 1 model) | ~53 ms |
| TTA + GPU forward pass (×4 augmentations, 5-fold ensemble) | ~263 ms |
| Peak extraction (soft-argmax) | ~1 ms |
| **Total — 5-fold ensemble + TTA** | **~273 ms / image** |

> **Note on inference timing**: times are measured by running the full 5-fold ensemble (`ensemble_tta_predict`) 10 times on a single LIDC image (3 GPU warmup passes), using `torch.cuda.Event` for GPU timing. Preprocessing and peak extraction run once per image regardless of ensemble size.

---

## Results

Average MDE\_all across 5 folds (validation sets): **86.9 px**

| Fold | Best MDE\_all | Best Epoch |
|------|--------------|------------|
| 1 | 88.8 px | 29 |
| 2 | 84.7 px | 101 |
| 3 | 88.4 px | 21 |
| 4 | 86.7 px | 16 |
| 5 | 85.8 px | 21 |

