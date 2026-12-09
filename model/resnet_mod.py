# ============================================================
#  model/resnet_mod.py  (SRM + ResNet50, fixed)
# ============================================================

import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torchvision.models.resnet import ResNet, BasicBlock, Bottleneck

__all__ = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152", "res50nodown"]

# ------------------------------------------------------------
# 官方预训练权重路径
# ------------------------------------------------------------
model_urls = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-b627a593.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-63fe2227.pth",
    "resnet152": "https://download.pytorch.org/models/resnet152-394f9c45.pth",
}


# ------------------------------------------------------------
# 自定义 ResNet（支持修改输入通道数）
# ------------------------------------------------------------
class CustomResNet(ResNet):
    def __init__(self, block, layers, num_classes=2, zero_init_residual=False, **kwargs):
        super(CustomResNet, self).__init__(block, layers, num_classes=num_classes, **kwargs)

        self.fc = nn.Linear(self.fc.in_features, num_classes)
        self.in_channels = 3

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    # --------------------------------------------------------
    # 修改输入通道
    # --------------------------------------------------------
    def change_input(self, num_inputs=33):
        if num_inputs == self.in_channels:
            print(f"[ResNet] Input already {num_inputs} channels.")
            return

        print(f"[ResNet] Changing input from {self.in_channels} -> {num_inputs} channels.")

        old_conv = self.conv1
        new_conv = nn.Conv2d(
            num_inputs,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )

        with torch.no_grad():
            # 复制已有的前3通道权重
            new_conv.weight[:, :self.in_channels, :, :] = old_conv.weight
            # 其余通道随机初始化（避免shape错误）
            if num_inputs > self.in_channels:
                nn.init.kaiming_normal_(new_conv.weight[:, self.in_channels:, :, :], mode="fan_out", nonlinearity="relu")

        self.conv1 = new_conv
        self.in_channels = num_inputs

    # --------------------------------------------------------
    # 修改输出类别数
    # --------------------------------------------------------
    def change_output(self, num_classes):
        print(f"[ResNet] Changing output layer to {num_classes} classes.")
        in_features = self.fc.in_features
        self.fc = nn.Linear(in_features, num_classes)

    # --------------------------------------------------------
    # 前向传播
    # --------------------------------------------------------
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        features = torch.flatten(x, 1)
        out = self.fc(features)
        return out, features

# ------------------------------------------------------------
# 构造不同深度的ResNet模型
# ------------------------------------------------------------
def resnet18(pretrained=False, num_classes=2):
    model = CustomResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    if pretrained:
        state_dict = model_zoo.load_url(model_urls["resnet18"])
        model.load_state_dict(state_dict, strict=False)
    return model


def resnet34(pretrained=False, num_classes=2):
    model = CustomResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)
    if pretrained:
        state_dict = model_zoo.load_url(model_urls["resnet34"])
        model.load_state_dict(state_dict, strict=False)
    return model


def resnet50(pretrained=False, num_classes=2):
    model = CustomResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes)
    if pretrained:
        print("=> Loading pretrained ResNet50 weights (excluding final fc layer)...")
        state_dict = model_zoo.load_url(model_urls["resnet50"])
        # 删除全连接层的参数以避免维度不匹配
        state_dict.pop("fc.weight", None)
        state_dict.pop("fc.bias", None)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded keys: {missing}")
    return model

def res50nodown(pretrained=False, num_classes=2):
    """ResNet50 but without initial downsampling (stride=1, no maxpool)."""
    model = CustomResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes)

    # ----------- 修改：去掉第一层下采样 -----------
    # conv1: stride 2 → 1
    model.conv1.stride = (1, 1)

    # 去掉 maxpool
    model.maxpool = nn.Identity()

    # ----------- 正常加载预训练权重 -----------
    if pretrained:
        print("=> Loading pretrained ResNet50 weights for res50nodown")
        state_dict = model_zoo.load_url(model_urls["resnet50"])
        state_dict.pop("fc.weight", None)
        state_dict.pop("fc.bias", None)

        # 注意：原始权重 conv1 stride=2, 但 torch load 不会检查 stride
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded. missing={missing}")
    return model


def resnet101(pretrained=False, num_classes=2):
    model = CustomResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes)
    if pretrained:
        state_dict = model_zoo.load_url(model_urls["resnet101"])
        model.load_state_dict(state_dict, strict=False)
    return model


def resnet152(pretrained=False, num_classes=2):
    model = CustomResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes)
    if pretrained:
        state_dict = model_zoo.load_url(model_urls["resnet152"])
        model.load_state_dict(state_dict, strict=False)
    return model
