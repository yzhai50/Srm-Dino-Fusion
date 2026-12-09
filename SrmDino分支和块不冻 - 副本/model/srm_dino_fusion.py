
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel

from model.resnet_mod import resnet50
from srm3 import LearnableSRM


class SRMDINOv3Fusion(nn.Module):

    def __init__(
        self,
        num_classes=2,
        num_patches=5,
        dinov3_model_dir=(
            "/home/zhaiyuhang/"
            "models--facebook--dinov3-vitl16-pretrain-lvd1689m/"
            "snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51"
        ),
    ):
        super().__init__()

        if num_patches < 1:
            raise ValueError("num_patches must be >= 1")

        self.num_patches = num_patches

        # ====================================================
        # 1. SRM + ResNet branch
        # ====================================================
        self.srm_layer = LearnableSRM()

        self.srm_resnet = resnet50(
            pretrained=True,
            num_classes=num_classes,
        )

        self.srm_resnet.change_input(num_inputs=3)

        # ====================================================
        # 2. DINOv3 branch
        # ====================================================
        self.dinov3 = AutoModel.from_pretrained(
            dinov3_model_dir,
            local_files_only=True,
        )

        self.dinov3_dim = self.dinov3.config.hidden_size

        for param in self.dinov3.parameters():
            param.requires_grad = False

        self.dinov3.eval()

        self.dinov3_adapter = nn.Sequential(
            nn.Linear(self.dinov3_dim, 1024),
            nn.ReLU(inplace=True),
        )

        # ====================================================
        # 3. Learnable Patch weights
        # ====================================================
        # 对于 K=5，使用原有权重作为初始化；
        # 对于其他 K，使用均匀权重初始化。
        if num_patches == 5:
            initial_weights = torch.tensor(
                [0.40, 0.25, 0.18, 0.12, 0.05],
                dtype=torch.float32,
            )
        else:
            initial_weights = torch.ones(
                num_patches,
                dtype=torch.float32,
            ) / num_patches

        # softmax(log(initial_weights)) = initial_weights
        # logits 是可学习参数，而不是固定 buffer。
        self.patch_weight_logits = nn.Parameter(
            torch.log(initial_weights)
        )

        # ====================================================
        # 4. Fusion classifier
        # ====================================================
        # SRM-ResNet: 2048
        # DINOv3 adapter: 1024
        # Total: 3072
        self.classifier = nn.Sequential(
            nn.Linear(2048 + 1024, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes),
        )

    def get_patch_weights(self):
        """
        返回归一化后的可学习 Patch 权重。
        """
        return F.softmax(
            self.patch_weight_logits,
            dim=0,
        )

    def forward(self, patches, dinov3_img):

        # patches: [B, K, 1, 96, 96]
        # dinov3_img: [B, 3, 224, 224]

        B, N, C, H, W = patches.shape

        if N != self.num_patches:
            raise ValueError(
                f"Model expects {self.num_patches} patches, "
                f"but received {N}. "
                "Check topk in train/test Dataset and model config."
            )

        # ====================================================
        # 1. Extract SRM-ResNet features from each Patch
        # ====================================================
        srm_features = []

        for i in range(N):

            patch = patches[:, i]  # [B, 1, 96, 96]

            srm = self.srm_layer(patch)

            out = self.srm_resnet(srm)

            # 兼容 resnet_mod 返回 (logits, features) 的情况
            if isinstance(out, (tuple, list)):
                feature = out[1]
            else:
                feature = out

            # 期望 feature: [B, 2048]
            if feature.ndim != 2 or feature.shape[1] != 2048:
                raise RuntimeError(
                    "Expected ResNet feature shape [B, 2048], "
                    f"but got {tuple(feature.shape)}. "
                    "Check model/resnet_mod.py output."
                )

            srm_features.append(feature)

        # [B, K, 2048]
        srm_features = torch.stack(
            srm_features,
            dim=1,
        )

        # ====================================================
        # 2. Learnable weighted Patch fusion
        # ====================================================
        # [K]
        patch_weights = self.get_patch_weights()

        # [1, K, 1]
        patch_weights = patch_weights.to(
            dtype=srm_features.dtype
        ).view(1, N, 1)

        # [B, 2048]
        f_srm = torch.sum(
            srm_features * patch_weights,
            dim=1,
        )

        # ====================================================
        # 3. DINOv3 full-image feature
        # ====================================================
        # Backbone frozen, no gradient needed for this branch.
        self.dinov3.eval()

        with torch.no_grad():
            outputs = self.dinov3(
                pixel_values=dinov3_img,
                return_dict=True,
            )

            # CLS token: [B, 1024]
            f_dino = outputs.last_hidden_state[:, 0, :]

        # Adapter remains trainable.
        f_dino = self.dinov3_adapter(f_dino)

        # ====================================================
        # 4. Feature fusion and classification
        # ====================================================
        # [B, 3072]
        feat = torch.cat(
            [f_srm, f_dino],
            dim=1,
        )

        logits = self.classifier(feat)

        return logits
