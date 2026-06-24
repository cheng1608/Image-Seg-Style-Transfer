"""
前景合成模块 - 将提取的前景图像合成到新背景中
支持简单的色彩协调（harmonization）处理
"""
import numpy as np
import cv2


class Compositor:
    """
    前景-背景合成器。
    支持直接粘贴、边缘羽化、以及简单的颜色协调。
    """

    @staticmethod
    def composite(
        foreground: np.ndarray,
        background: np.ndarray,
        position: tuple = (0, 0),
        scale: float = 1.0,
        edge_feather: int = 3,
        harmonize: bool = True,
    ) -> np.ndarray:
        """
        将前景合成到背景上。

        Args:
            foreground: RGBA 前景图像 (H, W, 4)
            background: RGB/BGR 背景图像 (H, W, 3)
            position: (x, y) 前景在背景上的左上角位置
            scale: 前景缩放比例
            edge_feather: 边缘羽化像素数
            harmonize: 是否启用简单颜色协调

        Returns:
            composite: 合成结果 RGB 图像 (H, W, 3)
        """
        fg = foreground.copy().astype(np.float32)

        # 缩放前景
        if scale != 1.0:
            new_w = int(fg.shape[1] * scale)
            new_h = int(fg.shape[0] * scale)
            fg = cv2.resize(fg, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # 分离 RGB 和 Alpha
        fg_rgb = fg[:, :, :3]
        alpha = fg[:, :, 3:4] / 255.0

        # 羽化 alpha 通道
        if edge_feather > 0:
            kernel_size = edge_feather * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (kernel_size, kernel_size), edge_feather)

        fg_h, fg_w = fg.shape[:2]
        bg_h, bg_w = background.shape[:2]
        x, y = position

        # 计算有效区域（处理越界）
        bg_x1 = max(0, x)
        bg_y1 = max(0, y)
        bg_x2 = min(bg_w, x + fg_w)
        bg_y2 = min(bg_h, y + fg_h)

        fg_x1 = max(0, -x)
        fg_y1 = max(0, -y)
        fg_x2 = fg_w - max(0, (x + fg_w) - bg_w)
        fg_y2 = fg_h - max(0, (y + fg_h) - bg_h)

        if bg_x2 <= bg_x1 or bg_y2 <= bg_y1:
            return background.astype(np.uint8)

        # 提取有效区域
        roi_bg = background[bg_y1:bg_y2, bg_x1:bg_x2].astype(np.float32)
        roi_fg = fg_rgb[fg_y1:fg_y2, fg_x1:fg_x2]
        roi_alpha = alpha[fg_y1:fg_y2, fg_x1:fg_x2]

        # 简单颜色协调：调整前景亮度以匹配背景局部区域
        if harmonize:
            roi_fg = Compositor._simple_harmonize(roi_fg, roi_bg, roi_alpha)

        # Alpha 混合 — 统一维度
        if roi_alpha.ndim == 2:
            roi_alpha = roi_alpha[:, :, np.newaxis]
        roi_composite = roi_fg * roi_alpha + roi_bg * (1.0 - roi_alpha)

        # 输出
        result = background.copy().astype(np.float32)
        result[bg_y1:bg_y2, bg_x1:bg_x2] = roi_composite

        return result.clip(0, 255).astype(np.uint8)

    @staticmethod
    def _simple_harmonize(
        fg: np.ndarray,
        bg: np.ndarray,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """
        简单的颜色协调：调整前景亮度/色彩统计以匹配背景区域。

        使用 Reinhard 风格的均值-方差对齐。
        """
        # 只在前景不透明的区域统计
        if alpha.ndim == 3 and alpha.shape[-1] == 1:
            alpha = alpha[..., 0]
        fg_mask = alpha > 0.5

        if fg_mask.sum() < 100:
            return fg

        # 转换为 LAB 色彩空间进行协调
        fg_lab = cv2.cvtColor(fg.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

        for c in range(3):
            fg_ch = fg_lab[:, :, c]
            bg_ch = bg_lab[:, :, c]

            fg_mean = fg_ch[fg_mask].mean()
            fg_std = fg_ch[fg_mask].std()
            bg_mean = bg_ch[fg_mask].mean()
            bg_std = bg_ch[fg_mask].std()

            if bg_std < 1e-6:
                continue

            # 对齐均值和标准差
            fg_ch[fg_mask] = (fg_ch[fg_mask] - fg_mean) / (fg_std + 1e-6) * bg_std + bg_mean
            fg_lab[:, :, c] = np.clip(fg_ch, 0, 255)

        return cv2.cvtColor(fg_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    @staticmethod
    def composite_poisson(
        foreground: np.ndarray,
        background: np.ndarray,
        mask: np.ndarray,
        position: tuple = (0, 0),
        scale: float = 1.0,
        clone_type: str = "normal",
    ) -> np.ndarray:
        """
        使用泊松融合 (Poisson Blending) 将前景合成到背景上。

        基于 OpenCV seamlessClone，能够自然地将前景物体融入到新背景中，
        自动匹配前景与背景的梯度，消除拼接痕迹。

        Args:
            foreground: RGBA 前景图像 (H, W, 4)
            background: RGB/BGR 背景图像 (H, W, 3)
            mask: 二值 mask (H, W), dtype=uint8, 前景区域为 255
            position: (x, y) 前景在背景上的左上角位置
            scale: 前景缩放比例
            clone_type: "normal" | "mixed" | "monochrome"

        Returns:
            composite: 合成结果 RGB 图像 (H, W, 3)
        """
        fg_rgb = foreground[:, :, :3].copy()

        # 从 RGBA 前景提取 mask（如果未单独提供）
        if mask is None and foreground.shape[-1] == 4:
            mask = foreground[:, :, 3]

        # 缩放
        if scale != 1.0:
            new_w = int(fg_rgb.shape[1] * scale)
            new_h = int(fg_rgb.shape[0] * scale)
            fg_rgb = cv2.resize(fg_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # 确保 mask 是 uint8 二值图 (0/255)
        if mask.max() <= 1:
            mask = (mask * 255).astype(np.uint8)
        mask = (mask > 127).astype(np.uint8) * 255

        fg_h, fg_w = fg_rgb.shape[:2]
        bg_h, bg_w = background.shape[:2]
        x, y = position

        # 裁剪到背景边界内
        bg_x1 = max(0, x)
        bg_y1 = max(0, y)
        bg_x2 = min(bg_w, x + fg_w)
        bg_y2 = min(bg_h, y + fg_h)

        fg_x1 = max(0, -x)
        fg_y1 = max(0, -y)
        fg_x2 = fg_w - max(0, (x + fg_w) - bg_w)
        fg_y2 = fg_h - max(0, (y + fg_h) - bg_h)

        if bg_x2 <= bg_x1 or bg_y2 <= bg_y1:
            return background.copy()

        crop_w = bg_x2 - bg_x1
        crop_h = bg_y2 - bg_y1

        fg_crop = fg_rgb[fg_y1:fg_y1 + crop_h, fg_x1:fg_x1 + crop_w]
        mask_crop = mask[fg_y1:fg_y1 + crop_h, fg_x1:fg_x1 + crop_w]

        center = (bg_x1 + crop_w // 2, bg_y1 + crop_h // 2)

        flags = {
            "normal": cv2.NORMAL_CLONE,
            "mixed": cv2.MIXED_CLONE,
            "monochrome": cv2.MONOCHROME_TRANSFER,
        }[clone_type]

        result = cv2.seamlessClone(fg_crop, background, mask_crop, center, flags)
        return result

    @staticmethod
    def resize_to_fit(
        foreground: np.ndarray,
        background: np.ndarray,
        max_ratio: float = 0.8,
    ) -> tuple:
        """计算前景缩放和位置，使其适合背景"""
        fg_h, fg_w = foreground.shape[:2]
        bg_h, bg_w = background.shape[:2]

        scale = min(bg_w * max_ratio / fg_w, bg_h * max_ratio / fg_h, 1.0)

        new_w = int(fg_w * scale)
        new_h = int(fg_h * scale)

        x = (bg_w - new_w) // 2
        y = (bg_h - new_h) // 2

        return scale, (x, y)
