# ============================================================
#  model/__init__.py
#  (Modified for SRM + ResNet50 binary classification)
# ============================================================

from .resnet_mod import resnet18, resnet34, resnet50, resnet101, resnet152
import torch
from torch import nn


# ------------------------------------------------------------
# Load weights safely from checkpoints
# ------------------------------------------------------------
def load_weights(model, weights_path, map_location=None):
    print(f"=> Loading weights from {weights_path}")
    weights = torch.load(weights_path, map_location=map_location)

    if 'state_dict' in weights:
        weights = weights['state_dict']

    # 兼容DataParallel或模型嵌套key名
    new_state_dict = {}
    for k, v in weights.items():
        new_k = k.replace("module.", "") if k.startswith("module.") else k
        if new_k.startswith("model."):
            new_k = new_k[len("model."):]
        new_state_dict[new_k] = v

    # 加载权重
    model.load_state_dict(new_state_dict, strict=False)
    print("=> Weights loaded successfully (strict=False)")
    return model


# ------------------------------------------------------------
# 创建指定架构的模型
# ------------------------------------------------------------
def create_architecture(
    name_arch="res50nodown",
    pretrained=True,
    num_classes=2,
    num_inputs=6
):
    """
    Create a model (e.g. res50nodown) for AI-generated image detection
    - num_inputs: number of input channels (default 6 for RGB + SRM)
    - num_classes: number of output classes (2: real/fake)
    """
    if "res50" in name_arch:
        model = resnet50(pretrained=pretrained, num_classes=num_classes)
    elif "res18" in name_arch:
        model = resnet18(pretrained=pretrained, num_classes=num_classes)
    elif "res34" in name_arch:
        model = resnet34(pretrained=pretrained, num_classes=num_classes)
    elif "res101" in name_arch:
        model = resnet101(pretrained=pretrained, num_classes=num_classes)
    elif "res152" in name_arch:
        model = resnet152(pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture name: {name_arch}")

    # 修改输入通道数（用于SRM+RGB）
    if num_inputs != 3:
        model.change_input(num_inputs=num_inputs)
    return model


# ------------------------------------------------------------
# 模型工厂映射
# ------------------------------------------------------------
__all__ = [
    "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    "load_weights", "create_architecture"
]
