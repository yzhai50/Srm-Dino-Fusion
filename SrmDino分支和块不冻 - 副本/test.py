# testaccd.py
# SRM + DINOv3 融合模型检测代码
# 与 dataset_srm_dinov3.py 共享 Patch 提取函数
# 支持可学习 Patch 权重版本的 SRMDINOv3Fusion

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from transformers import AutoImageProcessor

# 必须使用修改后的 Dataset 文件
from dataset_srm_dino import smooth_crop_topk

# 必须与训练时使用的模型文件一致
from model.srm_dino_fusion import SRMDINOv3Fusion


# ============================================================
# 1. Config
# ============================================================

root_dir = "/home/zhaiyuhang/DATA/DIF"

model_path = (
    "/home/zhaiyuhang/SrmDino分支和块不冻/weight/weight_dinov3_srm40块/best_model.pth"
)

dinov3_model_dir = (
    "/home/zhaiyuhang/"
    "models--facebook--dinov3-vitl16-pretrain-lvd1689m/"
    "snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51"
)

batch_size = 128
num_workers = 4

# ------------------------------------------------------------
# 必须与训练时的配置完全一致
# ------------------------------------------------------------
crop_size = 96
stride = 96
topk = 1
image_size = 224

# 是否开启 CUDA 混合精度推理
USE_AMP = True

# 0 = Real, 1 = Fake
threshold = 0.5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

use_amp = USE_AMP and device.type == "cuda"

print("=" * 80)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("AMP:", use_amp)

print("Test root:", root_dir)
print("Model path:", model_path)
print(
    f"Patch config: crop={crop_size}, "
    f"stride={stride}, topk={topk}"
)
print("Image size:", image_size)
print("=" * 80)


# ============================================================
# 2. Test Dataset
# ============================================================

class TestSRMDINOv3Dataset(Dataset):

    def __init__(
        self,
        root_dir,
        image_mean,
        image_std,
        crop_size=96,
        stride=96,
        topk=1,
        image_size=224,
    ):
        self.root_dir = root_dir
        self.crop_size = crop_size
        self.stride = stride
        self.topk = topk
        self.image_size = image_size

        if self.topk < 1:
            raise ValueError("topk must be >= 1.")

        if self.crop_size < 1 or self.stride < 1:
            raise ValueError(
                "crop_size and stride must be >= 1."
            )

        self.samples = []

        extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        )

        class_dirs = [
            ("0_real", 0),
            ("1_fake", 1),
        ]

        for folder_name, label in class_dirs:
            folder = os.path.join(root_dir, folder_name)

            if not os.path.isdir(folder):
                continue

            for filename in sorted(os.listdir(folder)):
                if filename.lower().endswith(extensions):
                    path = os.path.join(folder, filename)
                    self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(
                f"No images found in {root_dir}. "
                "Expected 0_real/ and/or 1_fake/."
            )

        # 与训练 Dataset 保持一致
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
            label == 0 for _, label in self.samples
        )
        num_fake = sum(
            label == 1 for _, label in self.samples
        )

        print(
            f"\n[Dataset] {root_dir}\n"
            f"  Total : {len(self.samples)}\n"
            f"  Real  : {num_real}\n"
            f"  Fake  : {num_fake}\n"
            f"  Crop  : {self.crop_size}\n"
            f"  Stride: {self.stride}\n"
            f"  TopK  : {self.topk}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        path, label = self.samples[idx]

        try:
            with Image.open(path) as image:
                img = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read image: {path}"
            ) from exc

        # ----------------------------------------------------
        # Branch 1: SRM + ResNet
        # ----------------------------------------------------
        img_np = np.asarray(img)

        gray = cv2.cvtColor(
            img_np,
            cv2.COLOR_RGB2GRAY,
        )

        # 直接调用训练 Dataset 使用的 Patch 提取函数
        # 选择最平滑的 topk 个 Patch
        patches = smooth_crop_topk(
            gray,
            crop_size=self.crop_size,
            stride=self.stride,
            topk=self.topk,
        )

        # [K, H, W]，归一化到 [0, 1]
        patches = np.asarray(
            patches,
            dtype=np.float32,
        ) / 255.0

        # [K, 1, H, W]
        patches = torch.from_numpy(
            np.ascontiguousarray(patches)
        ).float().unsqueeze(1)

        # ----------------------------------------------------
        # Branch 2: Full image + DINOv3
        # ----------------------------------------------------
        dinov3_img = self.dinov3_tf(img)

        return (
            patches,
            dinov3_img,
            label,
            path,
        )


# ============================================================
# 3. Check paths and load DINOv3 preprocessing config
# ============================================================

if not os.path.isdir(root_dir):
    raise FileNotFoundError(
        f"Test root not found: {root_dir}"
    )

if not os.path.isfile(model_path):
    raise FileNotFoundError(
        f"Model checkpoint not found: {model_path}"
    )

if not os.path.isdir(dinov3_model_dir):
    raise FileNotFoundError(
        f"DINOv3 model directory not found: "
        f"{dinov3_model_dir}"
    )

processor = AutoImageProcessor.from_pretrained(
    dinov3_model_dir,
    local_files_only=True,
)

image_mean = processor.image_mean
image_std = processor.image_std

print("\nDINOv3 preprocessing:")
print("Image size:", image_size)
print("Mean:", image_mean)
print("Std:", image_std)


# ============================================================
# 4. Load model and checkpoint
# ============================================================

# num_patches 必须与训练时的 topk 一致。
# 如果模型中有可学习的 patch_weight_logits，
# 对应参数也会从 checkpoint 中加载。
model = SRMDINOv3Fusion(
    num_classes=2,
    num_patches=topk,
    dinov3_model_dir=dinov3_model_dir,
)

try:
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
except TypeError:
    # 兼容不支持 weights_only 参数的旧版 PyTorch
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
    )

# 兼容常见 checkpoint 格式
if isinstance(checkpoint, dict):
    if "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
else:
    raise TypeError(
        f"Unsupported checkpoint format: "
        f"{type(checkpoint)}"
    )

if not isinstance(state, dict):
    raise TypeError(
        f"Model state must be a dict, got {type(state)}"
    )

# 兼容 DataParallel 保存的 module. 前缀
if state and all(
    key.startswith("module.") for key in state.keys()
):
    state = {
        key[len("module."):]: value
        for key, value in state.items()
    }

# 严格加载，防止模型结构或参数不一致时继续评估
model.load_state_dict(state, strict=True)

model = model.to(device)
model.eval()

# 如果模型定义了 DINOv3 backbone 属性，确保处于 eval 状态
if hasattr(model, "dinov3"):
    model.dinov3.eval()

print("\nModel weights loaded successfully.")
print("Checkpoint:", model_path)
print("Number of patches:", topk)

# 打印可学习 Patch 权重（如果当前模型实现了该接口）
if hasattr(model, "get_patch_weights"):
    with torch.no_grad():
        patch_weights = model.get_patch_weights()
        print(
            "Learned patch weights:",
            patch_weights.detach().cpu().numpy()
        )


# ============================================================
# 5. Metrics
# ============================================================

def calculate_metrics(y_true, y_pred, y_score):
    """
    标签约定：
        0 = Real
        1 = Fake

    y_score 为 Fake 类别的预测概率。
    """

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(y_true) == 0:
        raise ValueError(
            "Cannot evaluate an empty dataset."
        )

    acc = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    real_mask = y_true == 0
    fake_mask = y_true == 1

    real_acc = (
        accuracy_score(
            y_true[real_mask],
            y_pred[real_mask],
        )
        if real_mask.any()
        else float("nan")
    )

    fake_acc = (
        accuracy_score(
            y_true[fake_mask],
            y_pred[fake_mask],
        )
        if fake_mask.any()
        else float("nan")
    )

    # AUC/AP 仅在同时存在 Real 和 Fake 时计算
    if len(np.unique(y_true)) == 2:
        ap = average_precision_score(
            y_true,
            y_score,
        )
        auc = roc_auc_score(
            y_true,
            y_score,
        )
    else:
        ap = float("nan")
        auc = float("nan")

    # 行是真实标签，列是预测标签
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "total": len(y_true),
        "acc": acc,
        "ap": ap,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def print_metrics(name, metrics):

    print("\n" + "-" * 70)
    print("Dataset:", name)
    print("Samples:", metrics["total"])
    print(f"ACC       : {metrics['acc'] * 100:.2f}%")
    print(f"AP        : {metrics['ap']:.6f}")
    print(f"AUC       : {metrics['auc']:.6f}")
    print(f"Precision : {metrics['precision']:.6f}")
    print(f"Recall    : {metrics['recall']:.6f}")
    print(f"F1        : {metrics['f1']:.6f}")

    if np.isfinite(metrics["real_acc"]):
        print(
            f"Real ACC  : "
            f"{metrics['real_acc'] * 100:.2f}%"
        )
    else:
        print("Real ACC  : N/A")

    if np.isfinite(metrics["fake_acc"]):
        print(
            f"Fake ACC  : "
            f"{metrics['fake_acc'] * 100:.2f}%"
        )
    else:
        print("Fake ACC  : N/A")

    print("\nConfusion matrix:")
    print("                  Pred Real    Pred Fake")
    print(
        f"Actual Real       {metrics['tn']:>9}    "
        f"{metrics['fp']:>9}"
    )
    print(
        f"Actual Fake       {metrics['fn']:>9}    "
        f"{metrics['tp']:>9}"
    )

    print("-" * 70)


# ============================================================
# 6. Evaluate one dataset
# ============================================================

@torch.inference_mode()
def evaluate_dataset(test_dir):

    dataset = TestSRMDINOv3Dataset(
        root_dir=test_dir,
        image_mean=image_mean,
        image_std=image_std,
        crop_size=crop_size,
        stride=stride,
        topk=topk,
        image_size=image_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    print("\n" + "=" * 80)
    print("Evaluating:", test_dir)
    print("Images:", len(dataset))
    print("=" * 80)

    all_labels = []
    all_preds = []
    all_fake_scores = []

    for patches, dinov3_img, labels, _paths in tqdm(
        loader,
        desc=f"Testing {os.path.basename(test_dir)}",
        ncols=110,
    ):

        patches = patches.to(
            device,
            non_blocking=True,
        )

        dinov3_img = dinov3_img.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        if use_amp:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                logits = model(
                    patches,
                    dinov3_img,
                )
        else:
            logits = model(
                patches,
                dinov3_img,
            )

        # [B, 2]
        probs = F.softmax(
            logits.float(),
            dim=1,
        )

        # Fake 类别索引为 1
        fake_scores = probs[:, 1]

        # 使用 Fake 概率阈值进行二分类
        preds = (fake_scores >= threshold).long()

        all_labels.extend(
            labels.cpu().tolist()
        )
        all_preds.extend(
            preds.cpu().tolist()
        )
        all_fake_scores.extend(
            fake_scores.cpu().tolist()
        )

    metrics = calculate_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_score=all_fake_scores,
    )

    print_metrics(
        os.path.basename(test_dir),
        metrics,
    )

    return {
        "name": os.path.basename(test_dir),
        "labels": np.asarray(
            all_labels,
            dtype=np.int64,
        ),
        "preds": np.asarray(
            all_preds,
            dtype=np.int64,
        ),
        "fake_scores": np.asarray(
            all_fake_scores,
            dtype=np.float64,
        ),
        **metrics,
    }


# ============================================================
# 7. Evaluate all datasets
# ============================================================

all_results = []

for name in sorted(os.listdir(root_dir)):

    sub_dir = os.path.join(root_dir, name)

    if not os.path.isdir(sub_dir):
        continue

    has_real = os.path.isdir(
        os.path.join(sub_dir, "0_real")
    )

    has_fake = os.path.isdir(
        os.path.join(sub_dir, "1_fake")
    )

    if not (has_real or has_fake):
        continue

    # 不静默跳过模型维度错误、权重不匹配、CUDA OOM 等异常
    result = evaluate_dataset(sub_dir)
    all_results.append(result)


# ============================================================
# 8. Overall metrics
# ============================================================

if not all_results:
    raise RuntimeError(
        "No valid datasets found. "
        "Expected subdirectories containing "
        "0_real/ and/or 1_fake/."
    )

y_true_all = np.concatenate([
    result["labels"]
    for result in all_results
])

y_pred_all = np.concatenate([
    result["preds"]
    for result in all_results
])

y_score_all = np.concatenate([
    result["fake_scores"]
    for result in all_results
])

overall_metrics = calculate_metrics(
    y_true_all,
    y_pred_all,
    y_score_all,
)

print("\n" + "=" * 80)
print("OVERALL RESULTS")
print("=" * 80)
print("Datasets evaluated:", len(all_results))

print_metrics(
    "ALL DATASETS",
    overall_metrics,
)

print("\nEvaluation completed.")