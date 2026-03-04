"""
LungGuard 2026 — Model Architecture (Task 1)
=============================================
torch.compile is applied when CFG["compile_model"] is True.
Fuses CUDA kernels for ~20% GPU speedup (PyTorch 2.0+).
The compiled model's state_dict is identical to the uncompiled one.
"""

import torch
import torch.nn as nn
import timm

from src.config import CFG, DEVICE


def create_model(backbone_key: str) -> nn.Module:
    """
    Create a timm binary classifier and optionally compile it.

    Args:
        backbone_key: must be "convnext".

    Returns:
        nn.Module producing (B, 1) raw logits.
    """
    model = timm.create_model(
        CFG["backbones"][backbone_key],
        pretrained=True,
        num_classes=CFG["num_classes"],
        drop_rate=CFG["drop_rate"],
    )

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {CFG['backbones'][backbone_key]}")
    print(f"  Total params: {total:,} | Trainable: {trainable:,}")

    model = model.to(DEVICE)

    if CFG.get("compile_model", False):
        model = torch.compile(model)
        print("  torch.compile enabled — first epoch will be slower (compilation overhead)")

    return model


def get_loss_fn() -> nn.Module:
    """
    BCEWithLogitsLoss with pos_weight=2.0.

    WeightedRandomSampler controls batch composition (50/50).
    pos_weight=2.0 adds a mild medical prior: missing a nodule costs 2× a false alarm.
    """
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0], device=DEVICE))


def get_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    """
    AdamW with Layer-wise Learning Rate Decay (LLRD).

    Early layers (generic features) get lower LR to preserve ImageNet pretraining.
    Later layers and the classifier head get full LR to adapt to our task.
    """
    decay = CFG["llrd_decay"]
    head_params = []
    backbone_layers: dict[str, list] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(kw in name for kw in ("head", "classifier", "fc", "last_linear")):
            head_params.append(param)
        else:
            depth = "0"
            parts = name.split(".")
            for i, p in enumerate(parts):
                if p in ("stages", "blocks", "layers", "features", "denseblock"):
                    if i + 1 < len(parts) and parts[i + 1].isdigit():
                        depth = parts[i + 1]
                        break
            backbone_layers.setdefault(depth, []).append(param)

    sorted_depths = sorted(backbone_layers, key=int)
    n = len(sorted_depths) + 1
    param_groups = [
        {"params": backbone_layers[d], "lr": CFG["lr"] * (decay ** (n - 1 - i)),
         "weight_decay": CFG["weight_decay"]}
        for i, d in enumerate(sorted_depths)
    ]
    param_groups.append({"params": head_params, "lr": CFG["lr"],
                          "weight_decay": CFG["weight_decay"]})

    lr_min = CFG["lr"] * decay ** (n - 1)
    print(f"  LLRD: {len(param_groups)} groups | lr range: {lr_min:.2e} → {CFG['lr']:.2e}")
    return torch.optim.AdamW(param_groups)


def get_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.SequentialLR:
    """
    Linear warmup (warmup_epochs) → Cosine annealing (remaining epochs).

    Warmup prevents large gradient updates from destroying pretrained features
    while the randomly-initialized head is being fitted.
    """
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-2, end_factor=1.0, total_iters=CFG["warmup_epochs"],
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG["epochs"] - CFG["warmup_epochs"],
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[CFG["warmup_epochs"]],
    )
