"""
图像风格迁移模块 — Encoder-AdaIN-Decoder (Huang & Belongie, ICCV 2017)

处理链路:
  1. VGG-19 编码器（冻结，至 relu4_1）提取内容与风格特征
  2. AdaIN 层对齐通道统计量: AdaIN(x,y) = σ(y)·(x-μ(x))/σ(x) + μ(y)
  3. 解码器将风格化特征重建为图像（单次前向，毫秒级推理）
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# ──────────────────────────────────────────────
#  AdaIN
# ──────────────────────────────────────────────

def calc_mean_std(feat: torch.Tensor, eps: float = 1e-5):
    size = feat.size()
    assert len(size) == 4
    n, c = size[:2]
    feat_var = feat.view(n, c, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(n, c, 1, 1)
    feat_mean = feat.view(n, c, -1).mean(dim=2).view(n, c, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(
    content_feat: torch.Tensor, style_feat: torch.Tensor
) -> torch.Tensor:
    assert content_feat.size()[:2] == style_feat.size()[:2]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized * style_std.expand(size) + style_mean.expand(size)


def coral(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """保留内容颜色：将风格图的颜色统计对齐到内容图（CORAL）"""
    assert source.size()[0] == 3
    source_flat = source.view(3, -1)
    target_flat = target.view(3, -1)
    source_mean = source_flat.mean(dim=-1, keepdim=True)
    source_std = source_flat.std(dim=-1, keepdim=True)
    target_mean = target_flat.mean(dim=-1, keepdim=True)
    target_std = target_flat.std(dim=-1, keepdim=True)

    source_norm = (source_flat - source_mean.expand_as(source_flat)) / source_std.expand_as(source_flat)
    source_cov = torch.mm(source_norm, source_norm.t()) + torch.eye(3, device=source.device)

    target_norm = (target_flat - target_mean.expand_as(target_flat)) / target_std.expand_as(target_flat)
    target_cov = torch.mm(target_norm, target_norm.t()) + torch.eye(3, device=target.device)

    u_s, d_s, _ = torch.svd(source_cov)
    u_t, d_t, _ = torch.svd(target_cov)
    source_sqrt = torch.mm(torch.mm(u_s, d_s.pow(0.5).diag()), u_s.t())
    target_sqrt = torch.mm(torch.mm(u_t, d_t.pow(0.5).diag()), u_t.t())

    transfer = torch.mm(
        target_sqrt,
        torch.mm(torch.inverse(source_sqrt), source_norm),
    )
    transfer = transfer * target_std.expand_as(source_flat) + target_mean.expand_as(source_flat)
    return transfer.view(source.size())


# ──────────────────────────────────────────────
#  Decoder（镜像 VGG 编码器，池化层换为最近邻上采样）
# ──────────────────────────────────────────────

def build_decoder() -> nn.Sequential:
    return nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 256, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 128, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 64, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 3, (3, 3)),
    )


def _build_full_vgg() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(3, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
    )


def build_vgg_encoder() -> nn.Sequential:
    """VGG-19 归一化编码器，仅使用前 31 层（至 relu4_1）"""
    return nn.Sequential(*list(_build_full_vgg().children())[:31])


# ──────────────────────────────────────────────
#  Style Transfer Model
# ──────────────────────────────────────────────

class StyleTransferModel:
    """
    Encoder-AdaIN-Decoder 实时风格迁移。

    与 arbitrary_style_transfer 仓库推理链路一致:
      content/style → encode → AdaIN → decode → stylized image
    """

    def __init__(self, device: str | None = None, models_dir: str | Path | None = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(models_dir)

        self.decoder = build_decoder()
        self._load_weights()
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()

        for param in self.encoder.parameters():
            param.requires_grad = False

        print(f"AdaIN 风格迁移模型加载完成，设备: {self.device}")

    def _resolve_weight(self, names: list[str], min_size: int) -> Path:
        for name in names:
            path = self.models_dir / name
            if path.exists() and path.stat().st_size >= min_size:
                return path
        raise FileNotFoundError(
            f"缺少模型权重，请运行: python utils/download_models.py\n"
            f"需要以下文件之一: {', '.join(names)}"
        )

    def _load_weights(self):
        vgg_path = self._resolve_weight(["vgg_normalised.pth"], 70 * 1024 * 1024)
        decoder_path = self._resolve_weight(
            ["decoder.pth", "decoder_v2.pth"], 10 * 1024 * 1024
        )

        vgg_state = torch.load(vgg_path, map_location="cpu", weights_only=False)
        decoder_state = torch.load(decoder_path, map_location="cpu", weights_only=False)

        full_vgg = _build_full_vgg()
        full_vgg.load_state_dict(vgg_state)
        self.encoder = nn.Sequential(*list(full_vgg.children())[:31])
        self.decoder.load_state_dict(decoder_state)

    @staticmethod
    def _resize_transform(size: int) -> transforms.Compose:
        if size > 0:
            return transforms.Compose([transforms.Resize(size), transforms.ToTensor()])
        return transforms.Compose([transforms.ToTensor()])

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)

    def _transform_tensor(
        self,
        content: torch.Tensor,
        style: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        content_feat = self._encode(content)
        style_feat = self._encode(style)
        feat = adaptive_instance_normalization(content_feat, style_feat)
        feat = alpha * feat + (1.0 - alpha) * content_feat
        return self.decoder(feat)

    def transfer(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        alpha: float = 1.0,
        preserve_color: bool = False,
        content_size: int = 512,
        style_size: int = 512,
        **_,
    ) -> Image.Image:
        """
        单次前向传播完成风格迁移。

        Args:
            content_image: 内容图像
            style_image:   风格参考图像
            alpha:         风格强度 [0, 1]
            preserve_color: 保留内容颜色（CORAL 对齐）
            content_size:  内容图短边缩放尺寸（0=保持原尺寸）
            style_size:    风格图短边缩放尺寸（0=保持原尺寸）
        """
        alpha = float(np.clip(alpha, 0.0, 1.0))
        original_size = content_image.size

        content_tf = self._resize_transform(content_size)
        style_tf = self._resize_transform(style_size)

        content = content_tf(content_image.convert("RGB"))
        style = style_tf(style_image.convert("RGB"))

        if preserve_color:
            style = coral(style, content)

        content = content.unsqueeze(0).to(self.device)
        style = style.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self._transform_tensor(content, style, alpha)

        output = output.squeeze(0).cpu().clamp(0, 1)
        result = transforms.ToPILImage()(output)

        if result.size != original_size:
            result = result.resize(original_size, Image.LANCZOS)

        return result
