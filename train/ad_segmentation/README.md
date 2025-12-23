# YOLO 广告分割模型训练

> 🎯 训练 YOLO 分割模型，用于检测视频帧中的广告位置（广告牌、球衣广告）

---

## 📁 目录结构

```
ad_segmentation/
├── train_segmentation.py     # 训练脚本（主入口）
├── train_segmentation_bak.py # 旧版本训练脚本
├── dataset.yaml              # 数据集配置文件
├── ad_label_dataset/         # 标注数据集
│   ├── train/images/         # 训练集图片
│   ├── train/labels/         # 训练集标注
│   ├── val/images/           # 验证集图片
│   └── val/labels/           # 验证集标注
└── models/                   # 训练输出的模型
    ├── v6/                   # 版本 v6 的模型
    ├── v7/                   # 版本 v7 的模型
    └── v_20241213112233/     # 自动生成版本号的模型
```

---

## 🚀 快速开始

```bash
cd train/ad_segmentation

# 使用默认参数训练（版本号自动生成）
python train_segmentation.py

# 指定版本号训练
python train_segmentation.py --version v6

# 使用 GPU 训练
python train_segmentation.py --version v7 --device cuda
```

---

## ⚙️ 命令行参数

### 基础参数

| 参数 | 简写 | 默认值 | 说明 |
|------|------|--------|------|
| `--version` | `-v` | `v_yyyymmddhhmmss` | 模型版本号 |
| `--model` | `-m` | `yolo11n-seg.pt` | 基础模型 |
| `--data` | `-d` | `dataset.yaml` | 数据集配置文件 |

### 训练参数

| 参数 | 简写 | 默认值 | 说明 |
|------|------|--------|------|
| `--epochs` | `-e` | `100` | 训练轮数 |
| `--batch` | `-b` | `8` | 批次大小 |
| `--imgsz` | | `640` | 输入图片尺寸 |
| `--device` | | `auto` | 设备 (`auto`/`cpu`/`cuda`/`mps`) |
| `--lr0` | | `0.01` | 初始学习率 |
| `--patience` | | `20` | 早停耐心值 |
| `--workers` | | `4` | 数据加载线程数 |

### 数据增强参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mosaic` | `1.0` | 马赛克增强概率 (0.0-1.0) |
| `--close-mosaic` | `10` | 最后 N 轮关闭马赛克 |

### 其他选项

| 参数 | 说明 |
|------|------|
| `--resume` | 从检查点继续训练（指定 `last.pt` 路径） |

---

## 📝 使用示例

### 基础训练

```bash
# 默认配置训练
python train_segmentation.py --version v6
```

### 高精度训练

```bash
# 使用更大模型 + 更多轮次
python train_segmentation.py \
    --version v7 \
    --model yolo11m-seg.pt \
    --epochs 200 \
    --patience 30 \
    --device cuda
```

### 快速测试

```bash
# 小批次 + 少轮次（用于验证流程）
python train_segmentation.py \
    --version test \
    --epochs 5 \
    --batch 4
```

### 继续训练

```bash
# 从上次中断处继续
python train_segmentation.py \
    --resume models/v6/weights/last.pt \
    --version v6_continued
```

---

## 🎯 模型选择

| 模型 | 参数量 | 速度 | 精度 | 推荐场景 |
|------|--------|------|------|----------|
| `yolo11n-seg.pt` | 最少 | ⚡⚡⚡ | ⭐⭐ | CPU / 实时推理 |
| `yolo11s-seg.pt` | 较少 | ⚡⚡ | ⭐⭐⭐ | 平衡选择 |
| `yolo11m-seg.pt` | 中等 | ⚡ | ⭐⭐⭐⭐ | GPU 训练，追求精度 |
| `yolo11l-seg.pt` | 较多 | 慢 | ⭐⭐⭐⭐⭐ | 高精度需求 |

---

## 📤 输出结果

训练完成后，模型保存在 `models/{version}/`：

```
models/v6/
├── weights/
│   ├── best.pt              # ⭐ 最佳模型（用于推理）
│   └── last.pt              # 最后模型（可继续训练）
├── args.yaml                # 训练参数记录
├── results.csv              # 训练指标日志
├── results.png              # 训练曲线可视化
├── confusion_matrix.png     # 混淆矩阵
└── ...                      # 其他可视化文件
```

---

## 📊 数据集配置

当前 `dataset.yaml` 配置：

```yaml
path: ./ad_label_dataset
train: train/images
val: val/images

names:
  0: board_ad    # 广告牌
  1: jersey_ad   # 球衣广告

nc: 2
```

**数据规模**：663 个样本（530 训练 / 133 验证）

---

## 📈 训练指标

| 指标 | 说明 |
|------|------|
| `Box mAP50` | 边界框 IoU=0.5 时的平均精度 |
| `Box mAP50-95` | 边界框 IoU=0.5~0.95 的平均精度 |
| `Mask mAP50` | 分割掩码 IoU=0.5 时的平均精度 |
| `Mask mAP50-95` | 分割掩码 IoU=0.5~0.95 的平均精度 |

---

## 🔗 相关文件

- 主项目文档：[../../README.md](../../README.md)
- 数据集配置：[dataset.yaml](./dataset.yaml)
