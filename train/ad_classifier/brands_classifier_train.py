"""
brands_classifier_train.py - 训练二分类广告分类器 (每个品牌一个)

用法:
    python brands_classifier_train.py \
        --datasets-path ./datasets \
        --models-output-path ./models/brands_classifiers

功能:
    - 遍历 datasets 目录下的每个品牌目录
    - 每个品牌目录应包含 pos/ 和 neg/ 子目录
    - _common_other 目录包含所有品牌共享的负样本
    - 为每个品牌训练一个独立的二分类器 (brand vs other)
    - 输出: models/brands_classifiers/{brand}/ad_classifier.pt + classes-list.txt
"""

import argparse
import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset
from torchvision import transforms, models
from PIL import Image
from pathlib import Path


class AdClassifier(nn.Module):
    """基于 ResNet18 的广告分类器"""

    def __init__(self, num_classes=2):
        super().__init__()
        # 加载预训练的 ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # 替换最后的全连接层
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


class BinaryDataset(Dataset):
    """二分类数据集: 加载 pos 和 neg 目录的图片"""

    def __init__(self, pos_dirs: list, neg_dirs: list, transform=None):
        """
        Args:
            pos_dirs: 正样本目录列表
            neg_dirs: 负样本目录列表
            transform: 数据预处理/增强
        """
        self.transform = transform
        self.samples = []  # [(path, label), ...]

        # 加载正样本 (label=1)
        for pos_dir in pos_dirs:
            if os.path.exists(pos_dir):
                for img_file in os.listdir(pos_dir):
                    if img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(pos_dir, img_file), 1))

        # 加载负样本 (label=0)
        for neg_dir in neg_dirs:
            if os.path.exists(neg_dir):
                for img_file in os.listdir(neg_dir):
                    if img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(neg_dir, img_file), 0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def save_classes_list(output_dir: str, brand_name: str):
    """保存类别列表到文件"""
    classes_path = os.path.join(output_dir, "classes-list.txt")
    # 二分类: other=0, brand=1
    with open(classes_path, "w") as f:
        f.write("other\n")
        f.write(f"{brand_name}\n")
    print(f"   ✅ 类别列表已保存: {classes_path}")


def train_model(
    model, dataloaders, dataset_sizes, criterion, optimizer, device, num_epochs=20
):
    """训练模型的主循环"""
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        # 每个 epoch 都有训练和验证阶段
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.float() / dataset_sizes[phase]

            # 保存最佳模型
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        # 每5个epoch打印一次
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch + 1}/{num_epochs} - Val Acc: {epoch_acc:.4f}")

    time_elapsed = time.time() - since
    print(f"   训练完成，耗时: {time_elapsed:.0f}s, 最佳验证准确率: {best_acc:.4f}")

    model.load_state_dict(best_model_wts)
    return model, best_acc


def get_brand_dirs(datasets_path: str) -> list:
    """获取所有品牌目录 (排除 _common_other)"""
    brands = []
    for item in os.listdir(datasets_path):
        item_path = os.path.join(datasets_path, item)
        if (
            os.path.isdir(item_path)
            and not item.startswith("_")
            and not item.startswith(".")
        ):
            # 检查是否有 pos 目录
            if os.path.exists(os.path.join(item_path, "pos")):
                brands.append(item)
    return sorted(brands)


def train_single_brand(
    brand: str,
    datasets_path: str,
    output_dir: str,
    common_other_dir: str,
    data_transforms: dict,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
):
    """训练单个品牌的二分类器"""
    brand_path = os.path.join(datasets_path, brand)
    pos_dir = os.path.join(brand_path, "pos")
    neg_dir = os.path.join(brand_path, "neg")

    # 准备正样本目录列表
    pos_dirs = [pos_dir]

    # 准备负样本目录列表 (品牌专属 + 共享)
    neg_dirs = [neg_dir]
    if common_other_dir and os.path.exists(common_other_dir):
        neg_dirs.append(common_other_dir)

    # 创建数据集
    train_dataset = BinaryDataset(
        pos_dirs, neg_dirs, transform=data_transforms["train"]
    )
    val_dataset = BinaryDataset(pos_dirs, neg_dirs, transform=data_transforms["val"])

    if len(train_dataset) == 0:
        print(f"   ⚠️  跳过 {brand}: 没有找到数据")
        return None

    # 统计正负样本数量
    pos_count = sum(1 for _, label in train_dataset.samples if label == 1)
    neg_count = sum(1 for _, label in train_dataset.samples if label == 0)
    print(f"   📊 数据: pos={pos_count}, neg={neg_count}, total={len(train_dataset)}")

    # 划分训练集和验证集 (80% / 20%)
    total_size = len(train_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size

    generator = torch.Generator().manual_seed(42)
    train_subset, _ = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )
    _, val_subset = random_split(
        val_dataset, [train_size, val_size], generator=generator
    )

    dataloaders = {
        "train": DataLoader(
            train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        ),
        "val": DataLoader(
            val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        ),
    }
    dataset_sizes = {"train": len(train_subset), "val": len(val_subset)}

    # 初始化模型
    model = AdClassifier(num_classes=2).to(device)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 训练
    model, best_acc = train_model(
        model,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer,
        device,
        num_epochs=epochs,
    )

    # 保存模型
    brand_output_dir = os.path.join(output_dir, brand)
    os.makedirs(brand_output_dir, exist_ok=True)

    model_path = os.path.join(brand_output_dir, "ad_classifier.pt")
    torch.save(model.state_dict(), model_path)
    print(f"   💾 模型已保存: {model_path}")

    # 保存类别列表
    save_classes_list(brand_output_dir, brand)

    return best_acc


def main():
    parser = argparse.ArgumentParser(description="训练二分类广告分类器 (每个品牌一个)")
    parser.add_argument(
        "--datasets-path", required=True, help="数据集根目录 (包含各品牌子目录)"
    )
    parser.add_argument("--models-output-path", required=True, help="模型输出根目录")
    parser.add_argument(
        "--epochs", type=int, default=20, help="每个分类器的训练轮数 (默认: 20)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="批次大小 (默认: 32)"
    )
    parser.add_argument("--lr", type=float, default=0.001, help="学习率 (默认: 0.001)")
    parser.add_argument("--num-workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument(
        "--brands",
        nargs="+",
        default=None,
        help="指定要训练的品牌列表 (默认: 训练所有品牌)",
    )

    args = parser.parse_args()

    # 设备配置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 使用设备: MPS (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("🚀 使用设备: CUDA")
    else:
        device = torch.device("cpu")
        print("⚠️  使用设备: CPU (训练可能较慢)")

    # 数据增强和预处理
    data_transforms = {
        "train": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }

    # 获取品牌列表
    all_brands = get_brand_dirs(args.datasets_path)
    if args.brands:
        brands = [b for b in args.brands if b in all_brands]
        if len(brands) != len(args.brands):
            missing = set(args.brands) - set(brands)
            print(f"⚠️  未找到的品牌: {missing}")
    else:
        brands = all_brands

    print(f"\n📋 将训练 {len(brands)} 个品牌分类器: {brands}")

    # 共享负样本目录
    common_other_dir = os.path.join(args.datasets_path, "_common_other")
    if os.path.exists(common_other_dir):
        common_count = len(
            [
                f
                for f in os.listdir(common_other_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
        )
        print(f"📂 共享负样本目录: {common_other_dir} ({common_count} 张)")
    else:
        print(f"ℹ️  未找到共享负样本目录: {common_other_dir}")
        common_other_dir = None

    # 创建输出目录
    os.makedirs(args.models_output_path, exist_ok=True)

    # 训练每个品牌
    print("\n" + "=" * 60)
    results = {}
    for i, brand in enumerate(brands, 1):
        print(f"\n[{i}/{len(brands)}] 🏷️  训练品牌: {brand}")
        print("-" * 40)

        acc = train_single_brand(
            brand=brand,
            datasets_path=args.datasets_path,
            output_dir=args.models_output_path,
            common_other_dir=common_other_dir,
            data_transforms=data_transforms,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
        )
        if acc is not None:
            results[brand] = acc

    # 打印汇总
    print("\n" + "=" * 60)
    print("📊 训练结果汇总")
    print("=" * 60)
    for brand, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"   {brand}: {acc:.4f}")
    print("=" * 60)
    print(f"✅ 所有模型已保存到: {args.models_output_path}")


if __name__ == "__main__":
    main()
