"""
图像分割模块 - 基于 SAM (Segment Anything Model)
支持前景物体提取，输出 mask 和提取的前景图像
"""
import numpy as np
import torch
from PIL import Image
import cv2


class SegmentationModel:
    """
    封装 SAM 的图像分割器。
    提供自动分割（基于显著点）和交互式分割（点击/框选）两种模式。
    """

    def __init__(self, model_type: str = "vit_b", device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_type = model_type
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载 SAM 模型"""
        from segment_anything import sam_model_registry
        import os

        # 检查并下载模型权重
        model_path = self._get_model_path()
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"SAM 模型权重未找到: {model_path}\n"
                f"请运行: python utils/download_models.py 下载模型权重"
            )

        sam = sam_model_registry[self.model_type](checkpoint=model_path)
        sam.to(device=self.device)
        sam.eval()
        self.model = sam
        print(f"SAM ({self.model_type}) 加载完成，设备: {self.device}")

    def _get_model_path(self) -> str:
        """获取模型权重路径"""
        import os
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        os.makedirs(cache_dir, exist_ok=True)
        model_files = {
            "vit_b": "sam_vit_b_01ec64.pth",
            "vit_l": "sam_vit_l_0b3195.pth",
            "vit_h": "sam_vit_h_4b8939.pth",
        }
        return os.path.join(cache_dir, model_files[self.model_type])

    def segment_auto(self, image: np.ndarray) -> np.ndarray:
        """
        自动分割：对图像中心点做前景提示，提取最主要的物体。

        Args:
            image: BGR (OpenCV) 或 RGB numpy 数组，shape (H, W, 3)

        Returns:
            mask: 二值 mask (H, W)，True 表示前景
        """
        from segment_anything import SamPredictor

        # 确保 RGB
        if image.shape[-1] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image[..., 0].max() > 1.0 else image
        else:
            image_rgb = image

        h, w = image_rgb.shape[:2]
        predictor = SamPredictor(self.model)
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[w // 2, h // 2]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        best_idx = np.argmax(scores)
        return masks[best_idx]

    def segment_with_points(
        self,
        image: np.ndarray,
        points: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """
        交互式分割：用户点击前景/背景点来引导分割。

        Args:
            image: 输入图像 (H, W, 3) RGB 或 BGR
            points: (N, 2) 坐标数组 [x, y]
            labels: (N,) 标签，1=前景，0=背景

        Returns:
            mask: 二值 mask (H, W)
        """
        from segment_anything import SamPredictor

        if image.shape[-1] == 3 and image.dtype == np.uint8:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        predictor = SamPredictor(self.model)
        predictor.set_image(image_rgb)

        masks, scores, _ = predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True,
        )

        # 返回得分最高的 mask
        best_idx = np.argmax(scores)
        return masks[best_idx]

    def segment_with_box(self, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """
        框选分割：用边界框引导分割。

        Args:
            image: 输入图像 (H, W, 3)
            box: (4,) 数组 [x1, y1, x2, y2]

        Returns:
            mask: 二值 mask (H, W)
        """
        from segment_anything import SamPredictor

        if image.shape[-1] == 3 and image.dtype == np.uint8:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        predictor = SamPredictor(self.model)
        predictor.set_image(image_rgb)

        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box[None, :],
            multimask_output=True,
        )

        best_idx = np.argmax(scores)
        return masks[best_idx]

    def extract_foreground(
        self, image: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """
        使用 mask 提取前景（输出 RGBA）。

        Args:
            image: 输入图像 (H, W, 3)
            mask: 二值 mask (H, W)

        Returns:
            foreground: RGBA 图像 (H, W, 4)，背景透明
        """
        h, w = image.shape[:2]
        mask = mask.astype(np.uint8)

        # 平滑 mask 边缘
        mask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)
        mask = (mask > 0.5).astype(np.uint8)

        # 侵蚀一点以减少边缘伪影
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)

        if image.shape[-1] == 3:
            image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        else:
            image_rgba = image.copy()

        image_rgba[:, :, 3] = (mask * 255).astype(np.uint8)
        return image_rgba


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """PIL Image → numpy RGB array"""
    return np.array(image.convert("RGB"))


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    """numpy array → PIL Image"""
    if array.dtype != np.uint8:
        array = (array * 255).astype(np.uint8).clip(0, 255)
    if array.shape[-1] == 4:
        return Image.fromarray(array, "RGBA")
    return Image.fromarray(array, "RGB")
