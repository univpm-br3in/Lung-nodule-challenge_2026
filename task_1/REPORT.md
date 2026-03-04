# LungGuard 2026 — Task 1: Nodule Classification — Method Summary

**NoduLoCC2026 Challenge — Task 1: Binary Classification (Nodule vs. No Finding)**

---

## Architecture

The system uses a **ConvNeXtV2-B encoder** pre-trained on ImageNet-22k/1k, fine-tuned end-to-end as a binary classifier with a single-logit head and sigmoid output.

### Backbone — ConvNeXtV2-B

- Source: `convnextv2_base.fcmae_ft_in22k_in1k` (timm)
- All parameters fine-tuned (no frozen stages)
- Dropout rate: 0.3 on the classification head
- `torch.compile` enabled for ~20% GPU speedup (PyTorch 2.0+)

### Classification Head

```
ConvNeXtV2-B feature extractor → GlobalAvgPool → Dropout(0.3) → Linear(in_features, 1)
```

Output: single raw logit → sigmoid probability → threshold at 0.51

---

## Model Size

| Component | Parameters |
|---|---|
| ConvNeXtV2-B + head (per fold) | 87,693,825 |
| **Total (5-fold ensemble)** | **438,469,125** |

---

## Dataset

| Source | Class | Format | Images |
|---|---|---|---|
| LIDC | Nodule | 16-bit PNG | 113 |
| NIH | No Finding | 8-bit PNG | 15,705 |
| **Total** | | | **15,818** |

The dataset is heavily imbalanced. Class balance is enforced via WeightedRandomSampler and Mixup during training.

---

## Image Preprocessing

### Deterministic pipeline (cached in RAM by MONAI CacheDataset — computed once)

| Step | Operation |
|---|---|
| 1. Load | `cv2.IMREAD_UNCHANGED` — preserves 16-bit depth (PIL would silently convert to 8-bit) |
| 2. Normalize | 16-bit: percentile clip (1st–99th) → [0, 1]; 8-bit: ÷ 255 |
| 3. Resize | Letterbox to 512×512 (aspect ratio preserved, zero-padded) |
| 4. Denoise | Bilateral filter (d=5, σ_color=25, σ_space=25) — before CLAHE to avoid noise amplification |
| 5. CLAHE | Contrast Limited Adaptive Histogram Equalization (clip=3.0, tile=8×8) |

### Training augmentations (random — applied fresh every access, not cached)

| Augmentation | Parameters | Probability |
|---|---|---|
| Horizontal flip | — | 0.50 |
| Rotation | ±10° | 0.50 |
| Affine (shift + scale) | translate ±7.5%, scale ±10% | 0.50 |
| Contrast adjustment | gamma ∈ [0.8, 1.2] | 0.30 |
| Brightness shift | factors = 0.1 | 0.30 |
| Gaussian noise | std = 0.02 | 0.20 |
| Gaussian blur | σ ∈ [0.25, 0.75] | 0.15 |

Augmentation is applied **only to Nodule images** (label=1); No Finding images receive only the final normalization block.

### Final normalization (always last, shared by train and val)

Grayscale → repeat to 3 channels → ImageNet channel-wise normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) → `torch.Tensor`.

---

## Loss Function

**BCEWithLogitsLoss** with `pos_weight = 2.0`.

```
L = -1/N · Σ [ pos_weight · y · log(σ(x)) + (1 − y) · log(1 − σ(x)) ]
```

`pos_weight=2.0` encodes a medical prior: missing a nodule (false negative) is penalised twice as much as a false alarm (false positive). The WeightedRandomSampler already enforces 50/50 batches, so pos_weight acts as an additional safety margin for sensitivity.

---

## Class Balancing

Two complementary strategies:

1. **WeightedRandomSampler** — oversamples Nodule images so that each batch is 50% Nodule / 50% No Finding (`positive_fraction = 0.5`).
2. **Mixup** (α = 0.2) — blends pairs of training samples to produce soft labels, preventing minority-class memorisation.

No Finding images are also capped per fold (max 10,000 train / 3,000 val) to limit RAM usage without sacrificing all negative-class coverage.

---

## Training

| Setting | Value |
|---|---|
| Cross-validation | 5-fold StratifiedGroupKFold (patient-aware, no data leakage) |
| Epochs (max) | 50 |
| Early stopping patience | 20 epochs (on validation F1) |
| Batch size | 128 |
| Optimizer | AdamW + LLRD (decay = 0.8) |
| Base LR | 1×10⁻⁴ (head); decays toward earlier layers |
| Weight decay | 1×10⁻⁴ |
| LR schedule | Linear warmup (5 epochs) + cosine annealing |
| Gradient clipping | max norm = 1.0 |
| Mixed precision | AMP bfloat16 |

### Layer-wise Learning Rate Decay (LLRD)

The optimizer partitions parameters into groups by network depth. Earlier layers receive `lr × decay^(n−1−i)` while the classification head receives the full `lr`. This preserves low-level ImageNet features while allowing the deeper and task-specific layers to adapt freely.

### One-shot image caching

All 15,818 images are cached in RAM **once** before the fold loop (≈ 15 GB at 512×512 float32). Each fold reuses the cache via `torch.utils.data.Subset`, avoiding re-caching between folds (5× faster total setup).

### Checkpoint selection

Best checkpoint per fold = highest validation F1.

---

## Inference

### Test-Time Augmentation (TTA)

4 passes per fold model: identity, horizontal flip, +10° rotation, −10° rotation. Probabilities (after sigmoid) are averaged across all passes and all fold models.

```
prob_final = mean over {4 TTA passes × 5 fold models} of sigmoid(logit)
```

Total forward passes per image: **20**.

### Threshold

The classification threshold is selected via **F1 sweep** on the **Out-Of-Fold (OOF) predictions**.

OOF predictions are built as follows: after training all 5 folds, each fold model predicts on its own held-out validation set (images it never saw during training). Concatenating these 5 sets of predictions yields one probability per image across the entire dataset, always predicted by a model that did not train on it. This makes the OOF predictions an honest proxy for generalisation.

The threshold sweep tests every value from 0.05 to 0.95 (step 0.01) against the OOF probabilities, computing F1 at each step. The value that maximises F1 is selected:

```
for t in [0.05, 0.06, ..., 0.95]:
    predictions = (oof_probs >= t)
    compute F1(predictions, true_labels)

optimal threshold = 0.51  →  OOF F1 = 0.5490
```

This threshold is saved to `training_metadata.json` and used by `predict.py` to classify the challenge test images.

### Ensemble

5-fold ensemble: averaged probabilities from all 5 fold models after TTA.

### Training pipeline phases

The training script (`train_pipeline.py`) runs six sequential phases after each fold completes:

| Phase | Description |
|---|---|
| 1 | Fold training — one ConvNeXtV2-B checkpoint saved per fold |
| 2 | Per-fold post-training analysis — each fold model predicts on its own val set; threshold sweep + confusion matrix |
| 3 | **OOF evaluation** — fold-by-fold predictions concatenated → honest estimate of generalisation; F1 sweep → optimal threshold (0.51) |
| 4 | TTA preliminary check — all 5 models predict with TTA on the fold 1 val set to confirm that TTA improves predictions before adopting it at inference time; results are printed only, not saved, not used for submission |
| 5 | Inference time benchmark |
| 6 | Challenge summary + `training_metadata.json` |

> **Note on Phase 4**: Phase 4 was executed as a preliminary check to confirm that TTA produces better predictions than a single forward pass, before adopting it in the final inference. It is not a validation metric and does not influence the submission. The official validation figures are those from Phase 3 (OOF, threshold = 0.51). TTA is applied correctly and without leakage at test time via `predict.py`, where the challenge test images are unseen by all 5 models.

---

## Hardware & Timing

| | |
|---|---|
| **GPU** | NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM) |
| **Precision** | AMP bfloat16 |

### Training

| Fold | Best F1 | Best Epoch | Net Train Time | Total Time |
|------|---------|------------|----------------|------------|
| 1 | 0.5529 | 8 | 1552 s | 28 min |
| 2 | 0.5604 | 31 | 2758 s | 51 min |
| 3 | 0.5397 | 17 | 2040 s | 37 min |
| 4 | 0.5584 | 22 | 2317 s | 42 min |
| 5 | 0.5208 | 33 | 2787 s | 51 min |
| **Avg / Total** | **0.5464** | | **11,454 s (3.2 h)** | **12,734 s (3.5 h)** |

> At each validation epoch, Accuracy, Precision, Recall, AUC-ROC and Specificity were also computed and logged to TensorBoard.

### Inference (per image — 5-fold ensemble + TTA)

| Step | Time |
|---|---|
| Preprocessing (CPU): bilateral filter + CLAHE + letterbox + normalize | ~8.24 ms |
| GPU inference (4 TTA passes × 5 fold models = 20 forward passes) | ~84.99 ms (±0.34) |
| **Total** | **~93.22 ms / image** |

> **Note on inference timing**: measured over 50 runs (5 GPU warmup passes) on a real dataset image (first image of the fold 1 validation set, a real PNG file from the LIDC/NIH dataset), not a synthetic tensor. Preprocessing (disk read + bilateral filter + CLAHE + letterbox + normalization) is timed separately on CPU using `time.perf_counter`; GPU inference (20 forward passes: 4 TTA × 5 models) is timed using `torch.cuda.Event`, which accurately captures asynchronous GPU operations. The two times are summed to give the total per-image latency.

---


