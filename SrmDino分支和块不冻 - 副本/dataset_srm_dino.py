
# dataset_srm_dinov3.py

import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from transformers import AutoImageProcessor


# ============================================================
# DINOv3 本地模型路径
# ============================================================

DINOV3_MODEL_DIR = (
    "/home/zhaiyuhang/"
    "models--facebook--dinov3-vitl16-pretrain-lvd1689m/"
    "snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51"
)


# ============================================================
# Patch 平滑度
# 数值越小，Patch 越平滑
# ============================================================

def patch_smoothness(gray):

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
    )

    return float(
        np.mean(gx ** 2 + gy ** 2)
    )


# ============================================================
# 获取 Top-K 平滑 Patch
# ============================================================

def smooth_crop_topk(
    img_gray,
    crop_size=96,
    stride=96,
    topk=1,
):
    """
    根据 Sobel 梯度能量选择最平滑的 Top-K 个 Patch。

    Args:
        img_gray: 灰度图，形状 [H, W]
        crop_size: Patch 边长
        stride: 滑动窗口步长
        topk: 需要选择的 Patch 数量

    Returns:
        numpy.ndarray，形状 [topk, crop_size, crop_size]
    """

    if topk < 1:
        raise ValueError(
            f"topk must be >= 1, got {topk}"
        )

    if crop_size < 1 or stride < 1:
        raise ValueError(
            "crop_size and stride must be >= 1"
        )

    if img_gray.ndim != 2:
        raise ValueError(
            f"Expected grayscale image [H, W], "
            f"got shape {img_gray.shape}"
        )

    H, W = img_gray.shape

    candidates = []

    # --------------------------------------------------------
    # 滑动窗口提取候选 Patch
    # --------------------------------------------------------
    for y in range(
        0,
        H - crop_size + 1,
        stride,
    ):
        for x in range(
            0,
            W - crop_size + 1,
            stride,
        ):

            patch = img_gray[
                y:y + crop_size,
                x:x + crop_size,
            ]

            score = patch_smoothness(patch)

            candidates.append(
                (score, y, x, patch.copy())
            )

    # --------------------------------------------------------
    # 如果图像太小，没有完整 Patch，则缩放生成候选 Patch
    # --------------------------------------------------------
    if len(candidates) == 0:

        resized = cv2.resize(
            img_gray,
            (crop_size, crop_size),
            interpolation=cv2.INTER_AREA,
        )

        candidates.append(
            (
                patch_smoothness(resized),
                0,
                0,
                resized.copy(),
            )
        )

    # --------------------------------------------------------
    # 按平滑度升序排序
    # 分数越低，Patch 越平滑
    # --------------------------------------------------------
    candidates.sort(
        key=lambda item: item[0]
    )

    # --------------------------------------------------------
    # 选择 Top-K
    # --------------------------------------------------------
    selected = [
        item[3]
        for item in candidates[:topk]
    ]

    # --------------------------------------------------------
    # 候选 Patch 不足 Top-K 时复制最后一个 Patch
    # --------------------------------------------------------
    while len(selected) < topk:
        selected.append(
            selected[-1].copy()
        )

    # [K, crop_size, crop_size]
    return np.stack(
        selected,
        axis=0,
    ).astype(np.float32)


# ============================================================
# Dataset
# ============================================================

class SRMDINOv3Dataset(Dataset):

    def __init__(
        self,
        root_dir,
        dinov3_model_dir=DINOV3_MODEL_DIR,
        image_size=224,
        crop_size=96,
        stride=96,
        topk=1,
    ):

        self.root_dir = root_dir
        self.image_size = image_size
        self.crop_size = crop_size
        self.stride = stride
        self.topk = topk

        if self.topk < 1:
            raise ValueError(
                f"topk must be >= 1, got {self.topk}"
            )

        self.samples = []

        extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        )

        # ----------------------------------------------------
        # 收集数据
        # ----------------------------------------------------
        for name, label in [
            ("0_real", 0),
            ("1_fake", 1),
        ]:

            folder = os.path.join(
                root_dir,
                name,
            )

            if not os.path.isdir(folder):
                raise FileNotFoundError(
                    f"Dataset folder not found: {folder}"
                )

            for filename in sorted(
                os.listdir(folder)
            ):

                if filename.lower().endswith(extensions):

                    self.samples.append(
                        (
                            os.path.join(
                                folder,
                                filename,
                            ),
                            label,
                        )
                    )

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {root_dir}"
            )

        # ----------------------------------------------------
        # DINOv3 预处理配置
        # ----------------------------------------------------
        processor = AutoImageProcessor.from_pretrained(
            dinov3_model_dir,
            local_files_only=True,
        )

        image_mean = processor.image_mean
        image_std = processor.image_std

        # ----------------------------------------------------
        # 完整 RGB 图像预处理
        # 保持原来的 Resize -> ToTensor -> Normalize 流程
        # ----------------------------------------------------
        self.dinov3_tf = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=image_mean,
                std=image_std,
            ),
        ])

        num_real = sum(
            label == 0
            for _, label in self.samples
        )

        num_fake = sum(
            label == 1
            for _, label in self.samples
        )

        print(
            f"\n[SRMDINOv3Dataset] {root_dir}"
        )

        print(
            f"Samples: {len(self.samples)}"
        )

        print(
            f"Real: {num_real}, Fake: {num_fake}"
        )

        print(
            f"Patch config: crop_size={self.crop_size}, "
            f"stride={self.stride}, topk={self.topk}"
        )

        print(
            f"DINOv3 image_size={self.image_size}"
        )

        print(
            f"DINOv3 mean={image_mean}"
        )

        print(
            f"DINOv3 std={image_std}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        path, label = self.samples[idx]

        # ----------------------------------------------------
        # 读取原始图像
        # ----------------------------------------------------
        try:
            with Image.open(path) as image:
                img = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read image: {path}"
            ) from exc

        img_np = np.asarray(img)

        # ----------------------------------------------------
        # 1. SRM 分支：选择 Top-K 平滑 Patch
        # ----------------------------------------------------
        gray = cv2.cvtColor(
            img_np,
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)

        patches = smooth_crop_topk(
            gray,
            crop_size=self.crop_size,
            stride=self.stride,
            topk=self.topk,
        )

        # [K, H, W]，范围 [0, 1]
        patches = patches / 255.0

        # [K, 1, H, W]
        patches = torch.from_numpy(
            patches
        ).float().unsqueeze(1)

        # ----------------------------------------------------
        # 2. DINOv3 分支：完整 RGB 图像
        # ----------------------------------------------------
        dinov3_tensor = self.dinov3_tf(img)

        # patches: [K, 1, crop_size, crop_size]
        # dinov3_tensor: [3, image_size, image_size]
        return (
            patches,
            dinov3_tensor,
            label,
        )
