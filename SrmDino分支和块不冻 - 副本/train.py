import os
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_srm_dino import SRMDINOv3Dataset
from model.srm_dino_fusion import SRMDINOv3Fusion


# ============================================================
# Config
# ============================================================
train_dir = "/home/zhaiyuhang/DATA/aligned_dataset/train"
val_dir = "/home/zhaiyuhang/DATA/aligned_dataset/valid"

save_dir = "./weight_dinov3_srm40块"
os.makedirs(save_dir, exist_ok=True)

# -----------------------------
# Training parameters
# -----------------------------
epochs = 30
batch_size = 16

lr = 1e-4
weight_decay = 1e-5

patience = 1
lr_decay = 0.1
min_lr = 1e-7

num_workers = 4

# -----------------------------
# Patch parameters
# -----------------------------
# 选择最平滑的 topk 个灰度 Patch
# 可以改为 3、5、7 等正整数
topk = 1

crop_size = 96

# 新实验使用 stride=64。
# 如果要复现之前 stride=96 的实验，请改为 96，
# 并确保训练、验证、测试三者的 stride 完全一致。
stride = 96

# DINOv3 输入图像大小
image_size = 224

# -----------------------------
# DINOv3 model directory
# -----------------------------
dinov3_model_dir = (
    "/home/zhaiyuhang/"
    "models--facebook--dinov3-vitl16-pretrain-lvd1689m/"
    "snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51"
)

assert topk >= 1, "topk 必须大于等于 1"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

print("Patch count:", topk)
print("Patch crop size:", crop_size)
print("Patch stride:", stride)
print("DINOv3 image size:", image_size)
print("Save directory:", save_dir)
print("=" * 70)


# ============================================================
# Dataset
# ============================================================
train_dataset = SRMDINOv3Dataset(
    root_dir=train_dir,
    dinov3_model_dir=dinov3_model_dir,
    image_size=image_size,
    crop_size=crop_size,
    stride=stride,
    topk=topk
)

val_dataset = SRMDINOv3Dataset(
    root_dir=val_dir,
    dinov3_model_dir=dinov3_model_dir,
    image_size=image_size,
    crop_size=crop_size,
    stride=stride,
    topk=topk
)

print("=" * 70)
print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("=" * 70)


# ============================================================
# Collate
# ============================================================
def collate_fn(batch):
    patches, dinov3_img, label = zip(*batch)

    # [B, K, 1, crop_size, crop_size]
    patches = torch.stack(patches, dim=0)

    # [B, 3, image_size, image_size]
    dinov3_img = torch.stack(dinov3_img, dim=0)

    # [B]
    label = torch.tensor(label, dtype=torch.long)

    return patches, dinov3_img, label


# ============================================================
# DataLoader
# ============================================================
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    collate_fn=collate_fn,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    collate_fn=collate_fn,
    drop_last=False
)


# ============================================================
# Model
# ============================================================
model = SRMDINOv3Fusion(
    num_classes=2,
    num_patches=topk,
    dinov3_model_dir=dinov3_model_dir
).to(device)

if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)


# 获取实际模型，兼容 DataParallel
def get_model(model_instance):
    if isinstance(model_instance, nn.DataParallel):
        return model_instance.module
    return model_instance


model_to_inspect = get_model(model)


# ============================================================
# Check model configuration
# ============================================================
if hasattr(model_to_inspect, "num_patches"):
    actual_topk = model_to_inspect.num_patches

    if actual_topk != topk:
        raise ValueError(
            f"模型 num_patches={actual_topk}，"
            f"但数据集 topk={topk}，两者必须一致。"
        )

# 确认模型是否包含可学习的 Patch 权重
if not hasattr(model_to_inspect, "patch_weight_logits"):
    raise AttributeError(
        "当前模型没有 patch_weight_logits 参数。"
        "请先确认 model/srm_dinov3_fusion.py "
        "已经修改为支持可学习 Patch 权重的版本。"
    )


# ============================================================
# Print parameters
# ============================================================
total_params = sum(
    p.numel()
    for p in model_to_inspect.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model_to_inspect.parameters()
    if p.requires_grad
)

print("=" * 70)
print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Frozen parameters:    {total_params - trainable_params:,}")

print(
    "Patch weight logits trainable:",
    model_to_inspect.patch_weight_logits.requires_grad
)

print("=" * 70)


# ============================================================
# Patch weight helper
# ============================================================
def print_patch_weights(model_instance, prefix="Patch weights"):
    """
    打印可学习的 Patch 权重。
    权重应与数据集中 Patch 的平滑度排名对应：
    index 0 对应最平滑的 Patch。
    """
    model_instance = get_model(model_instance)

    if hasattr(model_instance, "get_patch_weights"):
        weights = model_instance.get_patch_weights()
    else:
        # 与模型定义一致：将 logits 通过 softmax 转为权重
        weights = torch.softmax(
            model_instance.patch_weight_logits,
            dim=0
        )

    weights = weights.detach().float().cpu()

    print(prefix + ":")
    print(
        "  ",
        [round(float(w), 6) for w in weights]
    )
    print(f"  Sum: {weights.sum().item():.6f}")


print_patch_weights(model, prefix="Initial patch weights")


# ============================================================
# Loss
# ============================================================
criterion = nn.CrossEntropyLoss()


# ============================================================
# Optimizer
# ============================================================
# patch_weight_logits 只要 requires_grad=True，
# 就会自动被加入优化器，无需额外添加。
optimizer = torch.optim.Adam(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=lr,
    weight_decay=weight_decay
)


# ============================================================
# LR helper
# ============================================================
def get_lr(optimizer_instance):
    return optimizer_instance.param_groups[0]["lr"]


# ============================================================
# Validation
# ============================================================
@torch.no_grad()
def validate(model_instance, loader):
    model_instance.eval()

    # 再次确保冻结的 DINOv3 主干保持 eval 模式
    model_to_inspect = get_model(model_instance)

    if hasattr(model_to_inspect, "dinov3"):
        model_to_inspect.dinov3.eval()

    total = 0
    correct = 0
    running_loss = 0.0

    pbar = tqdm(
        loader,
        desc="Validating",
        ncols=120
    )

    for patches, dinov3_img, label in pbar:
        patches = patches.to(
            device,
            non_blocking=True
        )

        dinov3_img = dinov3_img.to(
            device,
            non_blocking=True
        )

        label = label.to(
            device,
            non_blocking=True
        )

        logits = model_instance(
            patches,
            dinov3_img
        )

        loss = criterion(logits, label)

        batch_size_now = label.size(0)

        running_loss += loss.item() * batch_size_now

        pred = logits.argmax(dim=1)

        correct += (pred == label).sum().item()
        total += batch_size_now

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.0 * correct / max(total, 1):.2f}%"
        })

    avg_loss = running_loss / max(total, 1)
    acc = correct / max(total, 1)

    return avg_loss, acc


# ============================================================
# Training
# ============================================================
best_acc = 0.0
no_improve = 0

for epoch in range(1, epochs + 1):

    print("\n" + "=" * 70)
    print(
        f"Epoch [{epoch}/{epochs}] "
        f"| LR = {get_lr(optimizer):.6e}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Train mode
    # --------------------------------------------------------
    model.train()

    model_to_inspect = get_model(model)

    # model.train() 会递归切换所有子模块。
    # 因此需要将冻结的 DINOv3 主干重新设为 eval。
    if hasattr(model_to_inspect, "dinov3"):
        model_to_inspect.dinov3.eval()

    total = 0
    correct = 0
    running_loss = 0.0

    pbar = tqdm(
        train_loader,
        desc="Training",
        ncols=130
    )

    for patches, dinov3_img, label in pbar:

        # ----------------------------------------------------
        # Move to GPU
        # ----------------------------------------------------
        patches = patches.to(
            device,
            non_blocking=True
        )

        dinov3_img = dinov3_img.to(
            device,
            non_blocking=True
        )

        label = label.to(
            device,
            non_blocking=True
        )

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------
        optimizer.zero_grad(set_to_none=True)

        logits = model(
            patches,
            dinov3_img
        )

        loss = criterion(
            logits,
            label
        )

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------
        loss.backward()

        optimizer.step()

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------
        batch_size_now = label.size(0)

        running_loss += loss.item() * batch_size_now

        pred = logits.argmax(dim=1)

        correct += (pred == label).sum().item()
        total += batch_size_now

        train_acc_now = correct / max(total, 1)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{train_acc_now * 100:.2f}%"
        })

    train_acc = correct / max(total, 1)
    avg_loss = running_loss / max(total, 1)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------
    val_loss, val_acc = validate(
        model,
        val_loader
    )

    # --------------------------------------------------------
    # Print metrics and current weights
    # --------------------------------------------------------
    print("\n")
    print(f"Train Loss : {avg_loss:.6f}")
    print(f"Train Acc  : {train_acc * 100:.2f}%")
    print(f"Val Loss   : {val_loss:.6f}")
    print(f"Val Acc    : {val_acc * 100:.2f}%")

    print_patch_weights(
        model,
        prefix=f"Epoch {epoch} patch weights"
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------
    model_to_save = get_model(model)

    if val_acc > best_acc:

        best_acc = val_acc
        no_improve = 0

        save_path = os.path.join(
            save_dir,
            "best_model.pth"
        )

        # 保留 state_dict 格式，方便现有测试代码加载
        torch.save(
            model_to_save.state_dict(),
            save_path
        )

        print("\nSaved Best Model")
        print(f"Best Acc: {best_acc * 100:.2f}%")
        print(f"Saved to: {save_path}")

        # 同时保存一份当前最佳模型的 Patch 权重
        weights = model_to_save.get_patch_weights()
        weights_path = os.path.join(
            save_dir,
            "best_patch_weights.pt"
        )

        torch.save(
            weights.detach().cpu(),
            weights_path
        )

        print(f"Saved patch weights: {weights_path}")

    else:

        no_improve += 1

        print(
            f"\nNo Improvement "
            f"({no_improve}/{patience})"
        )

        # ----------------------------------------------------
        # Reduce LR
        # ----------------------------------------------------
        if no_improve >= patience:

            old_lr = get_lr(optimizer)
            new_lr = old_lr * lr_decay

            if new_lr < min_lr:
                print("\nLR too low. Stop training.")
                break

            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr

            no_improve = 0

            print(
                f"\nReduce LR: "
                f"{old_lr:.2e} -> {new_lr:.2e}"
            )


# ============================================================
# Finished
# ============================================================
print("\n" + "=" * 70)
print("Training Finished")
print(
    f"Best Validation Accuracy: "
    f"{best_acc * 100:.2f}%"
)
print(
    "Best model:",
    os.path.join(save_dir, "best_model.pth")
)
print(
    "Best patch weights:",
    os.path.join(save_dir, "best_patch_weights.pt")
)
print("=" * 70)
