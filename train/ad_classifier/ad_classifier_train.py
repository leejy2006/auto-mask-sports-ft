"""
ad_classifier_train.py - 训练多品牌广告分类器 (CNN)

用法:
    python ad_classifier_train.py --dataset ./datasets-v1 --model-output-path ./models/v1

功能:
    - 加载多品牌数据集 (ImageFolder 格式)
    - 训练 ResNet18 分类模型
    - 自动划分训练集和验证集
    - 保存最佳模型 (ad_classifier.pt) 和品牌列表 (brands-list.txt)
"""

import argparse
import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from pathlib import Path


class AdClassifier(nn.Module):
    """基于 ResNet18 的广告分类器"""

    def __init__(self, num_classes):
        super().__init__()
        # 加载预训练的 ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # 冻结前面的层 (可选，这里我们选择微调所有层，因为广告图片可能与 ImageNet 差异较大)
        # for param in self.backbone.parameters():
        #     param.requires_grad = False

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


def save_brands_list(classes, output_dir):
    """保存品牌列表和完整类别列表到文件"""
    # 保存完整类别列表 (用于模型推理时的索引映射)
    classes_path = os.path.join(output_dir, "classes-list.txt")
    with open(classes_path, "w") as f:
        for class_name in classes:
            f.write(f"{class_name}\n")
    print(f"✅ 完整类别列表已保存: {classes_path}")

    # 保存品牌列表 (排除 'other'，仅包含真正的品牌)
    brands_path = os.path.join(output_dir, "brands-list.txt")
    brands = [c for c in classes if c.lower() != "other"]
    with open(brands_path, "w") as f:
        for brand in brands:
            f.write(f"{brand}\n")
    print(f"✅ 品牌列表已保存: {brands_path} ({len(brands)} 个品牌)")


def train_model(
    model, dataloaders, dataset_sizes, criterion, optimizer, device, num_epochs=25
):
    """训练模型的主循环"""
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 10)

        # 每个 epoch 都有训练和验证阶段
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()  # 训练模式
            else:
                model.eval()  # 评估模式

            running_loss = 0.0
            running_corrects = 0

            # 迭代数据
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 梯度清零
                optimizer.zero_grad()

                # 前向传播
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # 反向传播和优化 (仅在训练阶段)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                # 统计
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.float() / dataset_sizes[phase]

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # 深度复制模型 (保存最佳模型)
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f"训练完成，耗时: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"最佳验证集准确率: {best_acc:.4f}")

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    return model


def main():
    parser = argparse.ArgumentParser(description="训练多品牌广告分类器 (CNN)")
    parser.add_argument(
        "--dataset", required=True, help="数据集根目录 (包含按品牌分类的子目录)"
    )
    parser.add_argument("--model-output-path", required=True, help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数 (默认: 20)")
    parser.add_argument(
        "--batch-size", type=int, default=32, help="批次大小 (默认: 32)"
    )
    parser.add_argument("--lr", type=float, default=0.001, help="学习率 (默认: 0.001)")
    parser.add_argument("--num-workers", type=int, default=4, help="数据加载线程数")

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

    # 创建输出目录
    os.makedirs(args.model_output_path, exist_ok=True)

    # 数据增强和预处理
    data_transforms = {
        "train": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),  # 随机水平翻转
                transforms.RandomRotation(10),  # 随机旋转
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2
                ),  # 随机调整亮度对比度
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

    # 加载完整数据集
    print(f"\n📂 加载数据集: {args.dataset}")
    full_dataset = datasets.ImageFolder(args.dataset)
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"✅ 检测到 {num_classes} 个类别: {class_names}")

    # 保存品牌列表
    save_brands_list(class_names, args.model_output_path)

    # 划分训练集和验证集 (80% / 20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # 应用转换 (注意: random_split 后无法直接对子集应用不同的 transform，
    # 这里我们简单地对所有数据应用 train transform，或者需要自定义 Dataset wrapper。
    # 为了简单起见，我们这里让 train 和 val 都使用 train transform 的 resize/normalize 部分，
    # 但为了严谨，我们通常会分别应用。这里为了代码简洁，我们假设 full_dataset 已经有了 transform，
    # 但 ImageFolder 初始化时没传。我们手动设置。)

    # 更好的做法是分别创建 dataset，但因为是同一个目录，我们用 wrapper 或者两次加载
    # 这里采用两次加载的方式，确保验证集不进行数据增强
    train_dataset_full = datasets.ImageFolder(
        args.dataset, transform=data_transforms["train"]
    )
    val_dataset_full = datasets.ImageFolder(
        args.dataset, transform=data_transforms["val"]
    )

    # 使用相同的随机种子再次划分，确保索引一致
    generator = torch.Generator().manual_seed(42)
    train_dataset, _ = random_split(
        train_dataset_full, [train_size, val_size], generator=generator
    )
    _, val_dataset = random_split(
        val_dataset_full, [train_size, val_size], generator=generator
    )

    print(f"📊 训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张")

    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        ),
    }
    dataset_sizes = {"train": len(train_dataset), "val": len(val_dataset)}

    # 初始化模型
    print("\n🏗️  初始化 ResNet18 模型...")
    model = AdClassifier(num_classes=num_classes).to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    # 优化所有参数
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # 或者使用 SGD: optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    # 开始训练
    print("\n🚀 开始训练...")
    model = train_model(
        model,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer,
        device,
        num_epochs=args.epochs,
    )

    # 保存模型
    save_path = os.path.join(args.model_output_path, "ad_classifier.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 模型已保存: {save_path}")


if __name__ == "__main__":
    main()
