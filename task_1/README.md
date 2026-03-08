# LungGuard 2026 — Task 1: Pulmonary Nodule Classification

**NoduLoCC2026 Challenge — Task 1: Binary Classification (Nodule vs. No Finding) on chest X-ray images.**

---

## Overview

This repository contains the complete solution for Task 1 of the NoduLoCC2026 challenge: classifying chest radiograph images as containing a pulmonary nodule or not.

The approach uses a **ConvNeXtV2-B encoder** (pre-trained on ImageNet-22k/1k) fine-tuned end-to-end as a binary classifier with a single-logit head. The final prediction is obtained via a 5-fold ensemble with Test-Time Augmentation (TTA).

---

## Repository Structure

```
task_1/
├── README.md                        # This file
├── REPORT.md                        # Detailed technical method report
├── requirements.txt                 # Python dependencies
├── train_pipeline.py                # Full 5-fold cross-validation training script
├── predict.py                       # Inference script (5-fold ensemble + TTA)
├── src/
│   ├── config.py                    # Centralized configuration (hyperparameters, paths)
│   ├── models.py                    # ConvNeXtV2-B classifier architecture
│   ├── dataset.py                   # Dataset, preprocessing, MONAI caching, augmentation
│   └── utils.py                     # TTA, ensemble inference, metrics, submission generation
├── models/
│   ├── best_convnext_fold1_*.pth    # Best checkpoint — fold 1
│   ├── best_convnext_fold2_*.pth    # Best checkpoint — fold 2
│   ├── best_convnext_fold3_*.pth    # Best checkpoint — fold 3
│   ├── best_convnext_fold4_*.pth    # Best checkpoint — fold 4
│   ├── best_convnext_fold5_*.pth    # Best checkpoint — fold 5
│   └── training_metadata.json       # Optimal threshold + OOF metrics
├── logs/
│   └── tensorboard/                 # TensorBoard training logs
├── Lung_Classification.ipynb        # Dataset exploration and training notebook
└── test_models_on_your_data.ipynb   # Notebook to run inference on custom data
```

> **Model weights** are tracked with Git LFS (`models/*.pth`, ~335 MB each). Make sure Git LFS is installed before cloning.

---

## Method Summary

A detailed technical description is available in [`REPORT.md`](REPORT.md). The key points are summarized below.

### Architecture

**Encoder**: ConvNeXtV2-B (`convnextv2_base.fcmae_ft_in22k_in1k`, timm) — all parameters fine-tuned
- Dropout rate: 0.3 on the classification head
- `torch.compile` enabled (~20% GPU speedup, PyTorch 2.0+)

**Classification Head**:
```
ConvNeXtV2-B feature extractor → GlobalAvgPool → Dropout(0.3) → Linear(1024, 1)
```

Output: single raw logit → sigmoid probability → threshold at 0.51.
87,693,825 parameters per fold model (438,469,125 total for 5-fold ensemble).

### Image Preprocessing

| Step | Operation |
|------|-----------|
| Load | `cv2.IMREAD_UNCHANGED` — preserves 16-bit depth |
| Normalize | 16-bit: percentile clip (1st–99th) → [0, 1]; 8-bit: ÷ 255 |
| Letterbox | Resize to 512×512 preserving aspect ratio (zero-pad) |
| Denoise | Bilateral filter (d=5, σ_color=25, σ_space=25) — before CLAHE |
| CLAHE | Contrast Limited AHE (clip=3.0, tile=8×8) |
| ImageNet norm | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] |

Deterministic steps are cached in RAM by MONAI `CacheDataset` (computed once, reused across all folds).

### Loss Function

**BCEWithLogitsLoss** with `pos_weight = 2.0`:

```
L = -1/N · Σ [ 2.0 · y · log(σ(x)) + (1 − y) · log(1 − σ(x)) ]
```

`pos_weight = 2.0` penalises false negatives (missed nodules) twice as much as false positives.

### Evaluation Metric

**F1 score** on the Out-Of-Fold (OOF) predictions:

```
F1 = 2 · Precision · Recall / (Precision + Recall)
```

The classification threshold is selected via grid search over [0.05, 0.95] (step 0.01) on the OOF probabilities. Optimal threshold: **0.51**.

### Training

| Setting | Value |
|---|---|
| Cross-validation | 5-fold StratifiedGroupKFold (patient-aware, no data leakage) |
| Epochs (max) | 50 |
| Early stopping patience | 20 epochs (on validation F1) |
| Batch size | 128 (50% Nodule / 50% No Finding via WeightedRandomSampler) |
| Optimizer | AdamW + LLRD (layer-wise decay = 0.8) |
| Learning rate | 1×10⁻⁴ (head), decaying toward earlier layers |
| LR schedule | Linear warmup (5 epochs) + cosine annealing |
| Weight decay | 1×10⁻⁴ |
| Gradient clipping | max norm = 1.0 |
| Precision | AMP bfloat16 |

**Training augmentation** (applied to Nodule images only): horizontal flip (50%), rotation ±10° (50%), affine shift/scale (50%), contrast adjustment (30%), brightness shift (30%), Gaussian noise (20%), Gaussian blur (15%).

**Class balancing**: WeightedRandomSampler (50/50 batches) + Mixup (α = 0.2). No Finding images capped at 10,000 train / 3,000 val per fold.

### Inference

- **TTA**: 4 passes per model (identity, horizontal flip, +10° rotation, −10° rotation); sigmoid probabilities are averaged
- **Ensemble**: 5 fold models × 4 TTA passes = **20 forward passes per image**
- Final probability = mean of all 20 outputs; classified as `Nodule` if ≥ 0.51

### Results (OOF — Out-Of-Fold)

| Fold | Best F1 | Best Epoch |
|------|---------|------------|
| 1 | 0.5529 | 8 |
| 2 | 0.5604 | 31 |
| 3 | 0.5397 | 17 |
| 4 | 0.5584 | 22 |
| 5 | 0.5208 | 33 |
| **Average** | **0.5464** | — |

**OOF ensemble metrics** (threshold = 0.51):

| Metric | Value |
|--------|-------|
| F1 | **0.5490** |
| Precision | 0.5999 |
| Recall | 0.5060 |
| Accuracy | 0.8519 |
| AUC-ROC | 0.7632 |
| Specificity | 0.9268 |

---

## Hardware

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM) |
| Precision | AMP bfloat16 |
| Total training time (5-fold) | ~3.5 hours |
| Inference (5-fold ensemble + TTA) | ~93 ms / image |

---

## Reproduction

### 1. Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended: ≥ 16 GB VRAM for batch size 128; ≥ 8 GB for inference only)
- Git with [Git LFS](https://git-lfs.com/) installed

### 2. Clone the repository

```bash
git lfs install
git clone <this-repo-url>
cd task_1
```

Git LFS will automatically download the model weights (`models/*.pth`).

### 3. Set up the environment

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 4. Prepare the dataset

The training script expects:
- **LIDC images**: 16-bit grayscale PNG files (e.g., `/content/data/lidc_png_16_bit/`)
- **NIH images**: 8-bit PNG files (e.g., `/content/data/nih_filtered_images/`)
- **Labels CSV**: `classification_labels.csv` with columns `file_name`, `label`, `patient_id`

Update paths in `src/config.py` if not running on Colab:

```python
CFG = {
    "lidc_dir":  "/path/to/lidc_png_16_bit/",
    "nih_dir":   "/path/to/nih_filtered_images/",
    "csv_file":  "/path/to/classification_labels.csv",
    ...
}
```

### 5. Train (optional — pre-trained weights are included)

```bash
python train_pipeline.py
```

This runs the full 5-fold cross-validation pipeline and saves:
- `models/best_convnext_fold{1..5}_*.pth` — best checkpoint per fold (highest val F1)
- `models/training_metadata.json` — optimal threshold + OOF metrics
- `logs/tensorboard/` — TensorBoard training logs

To monitor training:
```bash
tensorboard --logdir logs/tensorboard
```

### 6. Run inference

```bash
python predict.py --test_dir /path/to/test/images --output_dir /path/to/output/
```

Optional arguments:
```
--output_dir  /path/to/output/   (default: outputs/)
--threshold   0.51               (default: loaded from models/training_metadata.json)
```

This loads the 5 pre-trained checkpoints, runs the ensemble + TTA pipeline, and writes:

```
<output_dir>/classification_test_results.csv
```

### 7. Explore with notebooks

| Notebook | Purpose |
|---|---|
| `Lung_Classification.ipynb` | Dataset exploration and training (Colab) |
| `test_models_on_your_data.ipynb` | Run inference interactively on custom images |

---

## Pre-trained Weights

The five fold checkpoints are stored in the `models/` directory and tracked via Git LFS. Each file is ~335 MB (float32, 87.7 M parameters).

| File | Validation F1 | Best Epoch |
|---|---|---|
| `models/best_convnext_fold1_*.pth` | 0.5529 | 8 |
| `models/best_convnext_fold2_*.pth` | 0.5604 | 31 |
| `models/best_convnext_fold3_*.pth` | 0.5397 | 17 |
| `models/best_convnext_fold4_*.pth` | 0.5584 | 22 |
| `models/best_convnext_fold5_*.pth` | 0.5208 | 33 |

The optimal classification threshold is stored in `models/training_metadata.json`:

```json
{
  "ensemble_threshold": 0.51,
  "ensemble_metrics": { "f1": 0.5490, "precision": 0.5999, "recall": 0.5060, ... },
  "backbone": "convnext",
  "n_folds": 5
}
```

---

## Dependencies Summary

| Library | Role |
|---|---|
| PyTorch | Deep learning framework |
| timm | ConvNeXtV2-B pre-trained backbone |
| MONAI | Image caching (`CacheDataset`), determinism |
| OpenCV | Image I/O, bilateral filter, CLAHE, letterbox |
| scikit-learn | StratifiedGroupKFold, classification metrics |
| TensorBoard | Training monitoring |
