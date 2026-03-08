# LungGuard 2026 — Task 2: Pulmonary Nodule Localization

**NoduLoCC2026 Challenge — Task 2: Predict (x, y) center coordinates of pulmonary nodules in chest X-ray images.**

---

## Overview

This repository contains the complete solution for Task 2 of the NoduLoCC2026 challenge: localizing pulmonary nodules in LIDC chest radiograph images by predicting their center coordinates (x, y).

The approach uses a **ConvNeXtV2-B encoder** (pre-trained on ImageNet-22k/1k and further initialized from the Task 1 classification checkpoint) paired with a **Feature Pyramid Network (FPN) decoder** that produces a 128×128 Gaussian heatmap. The final prediction is obtained via a 5-fold ensemble with Test-Time Augmentation (TTA).

---

## Repository Structure

```
task_2/
├── README.md                      # This file
├── REPORT.md                      # Detailed technical method report
├── train_pipeline.py              # Full 5-fold cross-validation training script
├── predict.py                     # Inference script (5-fold ensemble + TTA)
├── localization_labels.csv        # Training annotations (179 nodules)
├── src/
│   ├── config.py                  # Centralized configuration (hyperparameters, paths)
│   ├── model.py                   # Encoder-decoder architecture + focal loss
│   ├── dataset.py                 # Dataset, preprocessing, augmentation
│   └── utils.py                   # TTA, peak extraction, Hungarian matching
├── models/
│   ├── fold_1.pth                 # Best checkpoint — fold 1
│   ├── fold_2.pth                 # Best checkpoint — fold 2
│   ├── fold_3.pth                 # Best checkpoint — fold 3
│   ├── fold_4.pth                 # Best checkpoint — fold 4
│   ├── fold_5.pth                 # Best checkpoint — fold 5
│   └── training_metadata.json     # Per-fold best detection thresholds
├── logs/
│   └── tensorboard/               # TensorBoard training logs (one subfolder per fold)
├── Lung_Localization.ipynb        # Dataset exploration notebook
└── test_models_on_your_data.ipynb # Notebook to run inference on custom data
```

> **Model weights** are tracked with Git LFS (`models/*.pth`, ~362 MB each). Make sure Git LFS is installed before cloning.

---

## Method Summary

A detailed technical description is available in [`REPORT.md`](REPORT.md). The key points are summarized below.

### Architecture

**Encoder**: ConvNeXtV2-B (90 M parameters total)
- Initialized from the Task 1 classification checkpoint (fold 2, F1 = 0.5604, epoch 31)
- Stages 0–1: frozen
- Stages 2–3: fine-tuned at a reduced learning rate (5×10⁻⁶)

**Decoder**: Feature Pyramid Network (FPN) heatmap head
```
C4 (1024ch, 16×16) → lateral 1×1 → ×2 upsample ─┐
C3 ( 512ch, 32×32) → lateral 1×1 ─────────────────┤ add → refine 3×3 → ×2 upsample ─┐
C2 ( 256ch, 64×64) → lateral 1×1 ────────────────────────────────────────────────────┤ add → refine 3×3 → ×2 upsample
                                                                                        └── 1×1 conv → sigmoid → (1, 128, 128)
```

**Output**: a 128×128 heatmap where each annotated nodule corresponds to a 2D Gaussian peak. Amplitude = `confidence / 3.0`. Sigma is adaptive: σ = 5 for high-confidence annotations (confidence ≥ 2.0), σ = 8 otherwise.

### Image Preprocessing

1. Convert to 8-bit grayscale (16-bit LIDC images are rescaled by ÷256)
2. CLAHE (clip limit = 3.0, tile grid = 8×8)
3. Bilateral filtering (d = 5, σ_color = 75, σ_space = 75)
4. Letterbox to 512×512 (preserves aspect ratio, pads with zeros)
5. ImageNet normalization (replicated across 3 channels)

### Loss Function

**CornerNet/CenterNet Focal Loss** (Law & Deng, 2018), adapted for continuous Gaussian heatmaps:

```
if p ≥ 0.3  (positive pixel):   loss = -(1 - p̂)² · log(p̂)
if p < 0.3  (negative pixel):   loss = -(1 - p)⁴ · p̂² · log(1 - p̂)

L = -1/N · Σ_{xy} [ pos_loss(x,y) + neg_loss(x,y) ]
```

where `p` is the ground-truth heatmap value, `p̂` is the predicted value, and N is the number of positive pixels.

### Evaluation Metric

**MDE_all** — Mean Detection Error with missed-detection penalty:

```
MDE_all = (Σ matched_distances + d_max × n_missed) / n_gt
```

- d_max = 118 px (penalty for each missed nodule)
- Matching via the **Hungarian algorithm** (optimal bipartite assignment)
- Detection threshold selected per fold via grid search over {0.02, 0.05, …, 0.50}

### Training

| Setting | Value |
|---|---|
| Cross-validation | 5-fold GroupKFold (patient-aware, no data leakage) |
| Epochs (max) | 200 |
| Early stopping patience | 30 epochs (on MDE_all) |
| Batch size | 16 |
| Optimizer | AdamW |
| Decoder LR | 3×10⁻⁴ |
| Encoder LR (unfrozen stages) | 5×10⁻⁶ |
| LR schedule | Linear warmup (5 epochs) + cosine annealing |
| Weight decay | 1×10⁻⁴ |
| Gradient clipping | max norm = 1.0 |

**Training augmentation**: random horizontal flip (50%), random rotation ±15° (50%), brightness/contrast shifts, Gaussian noise. Coordinates are updated jointly with the image.

### Inference

- **TTA**: 4 passes per model (identity, horizontal flip, +10° rotation, −10° rotation); heatmaps are averaged after inverse-transforming each augmented prediction
- **Ensemble**: TTA heatmaps from all 5 fold models are averaged before peak extraction
- **Peak extraction**: `skimage.peak_local_max` + soft-argmax refinement in a local (2σ+1)² window for sub-pixel precision; all peaks above the detection threshold are reported as (x, y) in the original image pixel space (one row per detected nodule)

### Results (Validation)

| Fold | Best MDE_all | Best Epoch |
|------|--------------|------------|
| 1 | 88.8 px | 29 |
| 2 | 84.7 px | 101 |
| 3 | 88.4 px | 21 |
| 4 | 86.7 px | 16 |
| 5 | 85.8 px | 21 |
| **Average** | **86.9 px** | — |

---

## Hardware

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM) |
| Precision | float32 |
| Total training time (5-fold) | 22 min 47 s |
| Inference (5-fold ensemble + TTA) | ~273 ms / image |

---

## Reproduction

### 1. Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended: ≥ 16 GB VRAM for batch size 16)
- Git with [Git LFS](https://git-lfs.com/) installed

### 2. Clone the repository

```bash
git lfs install
git clone <this-repo-url>
cd task_2
```

Git LFS will automatically download the model weights (`models/fold_*.pth`).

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
- **Image directory**: 16-bit grayscale PNG images from the LIDC dataset (e.g., `/content/data/lidc_png_16_bit/`)
- **Labels CSV**: `localization_labels.csv` (included in this repo)
- **Task 1 backbone checkpoint** (for training from scratch): `../task_1/models/best_convnext_fold2_f10.5604_ep31.pth`

Update paths in `src/config.py` if needed:

```python
CFG = {
    "lidc_dir": "/path/to/lidc_png_16_bit/",
    "backbone_ckpt": "/path/to/task1_checkpoint.pth",
    ...
}
```

### 5. Train (optional — pre-trained weights are included)

```bash
python train_pipeline.py
```

This runs the full 5-fold cross-validation pipeline and saves:
- `models/fold_1.pth` … `models/fold_5.pth` — best checkpoint per fold
- `models/training_metadata.json` — best detection thresholds per fold
- `logs/tensorboard/fold_{1-5}/` — TensorBoard training logs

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
--ckpt_dir    /path/to/models/   (default: models/)
```

This loads the 5 pre-trained checkpoints, runs the ensemble + TTA pipeline, and writes:

```
<output_dir>/localization_test_results.csv
```

Format: `file_name;x;y;confidence` (semicolon-separated, coordinates in original image pixel space).

### 7. Explore with notebooks

| Notebook | Purpose |
|---|---|
| `Lung_Localization.ipynb` | Dataset exploration and annotation visualization |
| `test_models_on_your_data.ipynb` | Run inference interactively on custom images |

---

## Pre-trained Weights

The five fold checkpoints are stored in the `models/` directory and tracked via Git LFS. Each file is ~362 MB (float32, 90 M parameters).

| File | Validation MDE_all | Best Epoch |
|---|---|---|
| `models/fold_1.pth` | 88.8 px | 29 |
| `models/fold_2.pth` | 84.7 px | 101 |
| `models/fold_3.pth` | 88.4 px | 21 |
| `models/fold_4.pth` | 86.7 px | 16 |
| `models/fold_5.pth` | 85.8 px | 21 |

The optimal detection threshold (used during inference) is stored in `models/training_metadata.json`:

```json
{
  "fold_best_thresholds": [0.02, 0.02, 0.02, 0.02, 0.02],
  "median_best_threshold": 0.02
}
```

---

## Dependencies Summary

| Library | Role |
|---|---|
| PyTorch | Deep learning framework |
| timm | ConvNeXtV2-B pre-trained backbone |
| OpenCV | Image I/O and bilateral filtering |
| scikit-image | CLAHE, peak detection |
| scikit-learn | GroupKFold cross-validation |
| scipy | Hungarian matching (`linear_sum_assignment`) |
| TensorBoard | Training logging |
