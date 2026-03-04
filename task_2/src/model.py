# LungGuard 2026 — Task 2: Nodule Localization — Model
#
# Encoder : ConvNeXtV2-B — Stages 0-1 frozen · Stages 2-3 unfrozen
# Hooks   : C2 (256ch, 64×64) after stages[1] · C3 (512ch, 32×32) after stages[2]
# Decoder : FPN — lateral 1×1 → TransposedConv up-blocks → refinement 3×3 → sigmoid
# Loss    : CenterNetFocalLoss  (CornerNet Focal Loss, Law & Deng 2018)

import os

import timm
import torch
import torch.nn as nn

from src.config import CFG, DEVICE


# ── FPN Decoder ───────────────────────────────────────────────────────────────

class FPNHeatmapDecoder(nn.Module):
    """
    Feature Pyramid Decoder with skip connections from three encoder scales.

        C4 (B, 1024, 16×16)  →  lateral 1×1  →  up×2  ─┐
        C3 (B,  512, 32×32)  →  lateral 1×1  ────────────┤ add → refine → up×2  ─┐
        C2 (B,  256, 64×64)  →  lateral 1×1  ────────────────────────────────────┤ add → refine → up×2
                                                                                   └── head → (B, 1, 128×128)
    """

    def __init__(self) -> None:
        super().__init__()
        # Lateral 1×1 projections — align channels before skip-add
        self.lat_c4 = nn.Conv2d(1024, 256, kernel_size=1, bias=False)
        self.lat_c3 = nn.Conv2d(512,  256, kernel_size=1, bias=False)
        self.lat_c2 = nn.Conv2d(256,  128, kernel_size=1, bias=False)

        # Transposed-conv up-blocks: double spatial resolution
        self.up4 = self._up_block(256, 256)   # (B, 256, 16, 16) → (B, 256, 32, 32)
        self.up3 = self._up_block(256, 128)   # (B, 256, 32, 32) → (B, 128, 64, 64)
        self.up2 = self._up_block(128,  64)   # (B, 128, 64, 64) → (B,  64, 128, 128)

        # Refinement 3×3 conv after each skip-add (smooths checkerboard / aliasing)
        self.ref3 = self._refine_block(256)
        self.ref2 = self._refine_block(128)

        # Output head: 64ch → 1ch sigmoid heatmap
        self.head = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    @staticmethod
    def _up_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    @staticmethod
    def _refine_block(ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor) -> torch.Tensor:
        p4 = self.lat_c4(c4)                             # (B, 256, 16, 16)
        p3 = self.ref3(self.up4(p4) + self.lat_c3(c3))  # (B, 256, 32, 32)
        p2 = self.ref2(self.up3(p3) + self.lat_c2(c2))  # (B, 128, 64, 64)
        p1 = self.up2(p2)                                # (B,  64, 128, 128)
        return self.head(p1)                             # (B,   1, 128, 128)


# ── Model ─────────────────────────────────────────────────────────────────────

class LocalizationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            CFG["backbone"], pretrained=True, num_classes=0, global_pool=""
        )
        self._freeze_encoder()

        # Forward hooks capture intermediate feature maps during encoder.forward_features()
        #   stages[1] output → C2: (B, 256, 64, 64)
        #   stages[2] output → C3: (B, 512, 32, 32)
        self._c2 = None
        self._c3 = None
        self._hooks = [
            self.encoder.stages[1].register_forward_hook(
                lambda m, i, o: setattr(self, "_c2", o)
            ),
            self.encoder.stages[2].register_forward_hook(
                lambda m, i, o: setattr(self, "_c3", o)
            ),
        ]

        self.decoder = FPNHeatmapDecoder()

    def _freeze_encoder(self) -> None:
        """Freeze all encoder params; then selectively unfreeze the last N stages."""
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        n = CFG.get("unfreeze_stages", 0)
        if n > 0:
            for stage in list(self.encoder.stages)[-n:]:
                for p in stage.parameters():
                    p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c4 = self.encoder.forward_features(x)   # hooks fire → _c2 and _c3 populated
        return self.decoder(self._c2, self._c3, c4)


# ── Loss ──────────────────────────────────────────────────────────────────────

class CenterNetFocalLoss(nn.Module):
    """
    CornerNet Focal Loss for continuous Gaussian heatmaps.
    Law & Deng (CornerNet, 2018), eq. 2 — adapted for confidence-scaled amplitudes.

      pos pixel (target >= pos_threshold): L = -(1 - pred)^alpha * log(pred)
      neg pixel (target  < pos_threshold): L = -(1 - target)^beta * pred^alpha * log(1 - pred)

    N = number of positive pixels (normalizer).
    pos_threshold=0.3 captures all peaks (minimum amplitude = conf/3 = 0.333 for conf=1).
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0, pos_threshold: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.pos_t = pos_threshold

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred     = pred.clamp(1e-6, 1.0 - 1e-6)
        pos      = (target >= self.pos_t).float()
        neg      = 1.0 - pos
        pos_loss = pos * (1.0 - pred).pow(self.alpha) * torch.log(pred)
        neg_loss = neg * (1.0 - target).pow(self.beta) * pred.pow(self.alpha) * torch.log(1.0 - pred)
        N        = pos.sum().clamp(min=1)
        return -(pos_loss.sum() + neg_loss.sum()) / N


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(load_backbone_weights: bool = True) -> LocalizationModel:
    """Build model. Optionally load Task 1 encoder weights (discards classification head)."""
    model = LocalizationModel()

    if load_backbone_weights:
        ckpt_path = CFG["backbone_ckpt"]
        if not os.path.exists(ckpt_path):
            print(f"WARNING: backbone checkpoint not found at {ckpt_path!r} — using ImageNet weights.")
        else:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # Task 1 checkpoint: weights stored under 'model_state_dict'
            raw = state.get("model_state_dict", state.get("state_dict", state))
            # Strip prefixes added by Task 1 wrapper / torch.compile
            encoder_state = {
                k.removeprefix("_orig_mod.").removeprefix("backbone.").removeprefix("model."): v
                for k, v in raw.items()
            }
            missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
            print(f"Backbone loaded from {ckpt_path}")
            if missing:
                print(f"  Missing keys ({len(missing)}): {missing[:3]}")
            if unexpected:
                print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:3]}")

    if CFG["compile_model"] and hasattr(torch, "compile"):
        model = torch.compile(model)

    return model.to(DEVICE)
