"""Neural network architectures for single-cell dysplasia regression and classification."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torchvision import models as tv_models


def _build_torchvision_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, int, nn.Module]:
    """Build a torchvision feature extractor returning pooled feature vectors (B, C) and last conv layer."""
    name = arch.lower()
    resnet_builders = {
        "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT),
        "resnet34": (tv_models.resnet34, tv_models.ResNet34_Weights.DEFAULT),
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT),
        "resnet101": (tv_models.resnet101, tv_models.ResNet101_Weights.DEFAULT),
        "resnet152": (tv_models.resnet152, tv_models.ResNet152_Weights.DEFAULT),
    }
    if name in resnet_builders:
        fn, default_weights = resnet_builders[name]
        net = fn(weights=default_weights if pretrained else None)
        in_features = net.fc.in_features
        target_layer = net.layer4[-1]
        net.fc = nn.Identity()
        return net, in_features, target_layer

    if name in {"efficientnet_b0", "efficientnet-b0"}:
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = tv_models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        target_layer = net.features[-1]
        net.classifier = nn.Identity()
        return net, in_features, target_layer

    if name == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = tv_models.convnext_tiny(weights=weights)
        in_features = net.classifier[2].in_features
        target_layer = net.features[-1]
        net.classifier[2] = nn.Identity()
        return net, in_features, target_layer

    raise KeyError(name)


def _build_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, int, nn.Module | None]:
    """Build feature extractor using torchvision first, falling back to timm for extended backbones."""
    clean_arch = arch.removesuffix("_nopretrain")
    use_pretrained = pretrained and not arch.endswith("_nopretrain")
    try:
        return _build_torchvision_backbone(clean_arch, use_pretrained)
    except KeyError:
        pass

    try:
        import timm
    except ImportError as exc:
        raise ValueError(
            f"Architecture {arch!r} is not in built-in torchvision backbones "
            "(resnet18/34/50/101/152, efficientnet_b0, convnext_tiny). "
            "Install `timm` (`pip install timm`) to use additional architectures."
        ) from exc

    backbone = timm.create_model(clean_arch, pretrained=use_pretrained, num_classes=0)
    target_layer: nn.Module | None = None
    for attr in ("layer4", "conv_head", "features", "stages"):
        if hasattr(backbone, attr):
            mod = getattr(backbone, attr)
            target_layer = mod[-1] if isinstance(mod, nn.Sequential) else mod
            break
    return backbone, int(backbone.num_features), target_layer


class DysplasiaNet(nn.Module):
    """CNN regressor/classifier for single-cell bone marrow dysplasia assessment (AKIRA).

    Follows Mori et al. (2020):
    - Pretrained ResNet-152 backbone truncated at global average pooling
    - Dropout (default 0.5) + optional intermediate FC layers + linear head (34 outputs)
    - Scaled sigmoid output (`max_values * sigmoid(logits)`) for regression mode
    """

    def __init__(
        self,
        arch: str = "resnet152",
        num_outputs: int = 34,
        pretrained: bool = True,
        dropout: float = 0.5,
        hidden_dims: Sequence[int] = (),
        max_values: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.num_outputs = int(num_outputs)
        self.backbone, in_dim, self.gradcam_layer = _build_backbone(arch, pretrained=pretrained)

        layers: list[nn.Module] = [nn.Dropout(p=dropout)]
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, int(h_dim)),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            prev_dim = int(h_dim)
        layers.append(nn.Linear(prev_dim, self.num_outputs))
        self.head = nn.Sequential(*layers)

        if max_values is not None:
            scale = torch.tensor(list(max_values), dtype=torch.float32)
            if scale.numel() != self.num_outputs:
                raise ValueError(
                    f"Length of max_values ({scale.numel()}) must match num_outputs ({self.num_outputs})."
                )
            self.register_buffer("max_values", scale)
        else:
            self.max_values = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        logits = self.head(feats)
        if self.max_values is not None:
            return torch.sigmoid(logits) * self.max_values
        return logits

    def parameter_groups(self, lr: float = 1e-4, tuning_rate: float = 0.1) -> list[dict]:
        """Differential learning rates: `lr * tuning_rate` (1e-5) for backbone, `lr` (1e-4) for head."""
        return [
            {"params": list(self.backbone.parameters()), "lr": lr * tuning_rate},
            {"params": list(self.head.parameters()), "lr": lr},
        ]
