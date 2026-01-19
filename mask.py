"""
mask.py - 视频广告打码工具

功能:
    1. 使用 YOLO 分割模型识别视频中的广告区域
    2. 使用 CNN 分类器识别广告品牌
    3. 对指定品牌的广告进行模糊/打码处理
    4. 输出处理后的视频

用法:
    # 使用默认配置 (从 default.json 读取)
    python mask.py --videos video1.mp4 video2.mp4

    # 自定义配置
    python mask.py \\
        --videos video1.mp4 video2.mp4 \\
        --output-path ./output \\
        --ad-seg-model-path ./models/ad_segment_models/v10.pt \\
        --ad-cls-model-path ./models/ad_classify_models/v1/ad_classifier.pt \\
        --mask-brands betway bet365
"""

import argparse
import json
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm


# 默认配置文件路径
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default.json")


def load_default_config():
    """加载默认配置"""
    if os.path.exists(DEFAULT_CONFIG_PATH):
        with open(DEFAULT_CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}


class AdClassifier(nn.Module):
    """广告品牌分类器 (与训练时一致)"""

    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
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


def load_classes_list(model_path):
    """从模型目录加载类别列表"""
    model_dir = os.path.dirname(model_path)
    classes_file = os.path.join(model_dir, "classes-list.txt")

    if not os.path.exists(classes_file):
        raise FileNotFoundError(f"找不到类别列表文件: {classes_file}")

    with open(classes_file, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    return classes


def apply_blur(frame, mask, blur_strength=51):
    """对指定区域应用高斯模糊"""
    # 确保模糊强度为奇数
    if blur_strength % 2 == 0:
        blur_strength += 1

    # 创建模糊版本
    blurred = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)

    # 确保 mask 是二值图像
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    # 归一化 mask 到 0-1
    mask = mask.astype(np.float32) / 255.0
    mask = np.expand_dims(mask, axis=2)

    # 混合原图和模糊图
    result = frame * (1 - mask) + blurred * mask
    return result.astype(np.uint8)


def process_video(
    video_path,
    output_path,
    seg_model,
    cls_model,
    classes,
    mask_brands,
    device,
    transform,
    conf_threshold=0.5,
    blur_strength=51,
    debug=False,
):
    """处理单个视频"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return False

    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 创建输出视频
    video_name = Path(video_path).stem
    suffix = "_masked_debug" if debug else "_masked"
    output_file = os.path.join(output_path, f"{video_name}{suffix}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    # 统计
    masked_count = 0
    total_ads = 0

    pbar = tqdm(total=total_frames, desc=f"处理 {video_name}", unit="帧")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO 分割检测广告区域
        results = seg_model(frame, conf=conf_threshold, verbose=False)

        combined_mask = np.zeros((height, width), dtype=np.uint8)
        debug_annotations = []  # 收集 debug 标注信息

        for result in results:
            if result.masks is None:
                continue

            # 获取原始尺寸的 masks (YOLO 会自动缩放到 orig_shape)
            masks_data = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for mask_raw, box, conf in zip(masks_data, boxes, confs):
                total_ads += 1
                x1, y1, x2, y2 = map(int, box)

                # 裁剪广告区域
                ad_patch = frame[y1:y2, x1:x2]
                if ad_patch.size == 0:
                    continue

                # CNN 分类
                ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                ad_tensor = (
                    transform(__import__("PIL").Image.fromarray(ad_pil))
                    .unsqueeze(0)
                    .to(device)
                )

                with torch.no_grad():
                    outputs = cls_model(ad_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    cls_conf, predicted = torch.max(probs, 1)
                    brand = classes[predicted.item()]
                    cls_conf_val = cls_conf.item()

                # 收集 debug 信息 (稍后绘制)
                if debug:
                    debug_annotations.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "seg_conf": conf,
                            "brand": brand,
                            "cls_conf": cls_conf_val,
                        }
                    )

                # 检查是否需要打码
                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    # 方案A: 使用边界框创建矩形 mask (完整覆盖)
                    cv2.rectangle(combined_mask, (x1, y1), (x2, y2), 255, -1)

        # 先应用模糊
        if np.any(combined_mask):
            frame = apply_blur(frame, combined_mask, blur_strength)

        # 后绘制 debug 标注 (在模糊后的帧上)
        if debug:
            for ann in debug_annotations:
                x1, y1, x2, y2 = ann["box"]
                # 绿色框 + YOLO 置信度
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                seg_label = f"SEG: {ann['seg_conf']:.2f}"
                cv2.putText(
                    frame,
                    seg_label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )
                # 橙色文字 + CNN 分类结果
                cls_label = f"{ann['brand']} ({ann['cls_conf']:.2f})"
                cv2.putText(
                    frame,
                    cls_label,
                    (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    2,
                )

        out.write(frame)
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    print(f"✅ {video_name}: 检测 {total_ads} 个广告, 打码 {masked_count} 个目标品牌")
    print(f"   输出: {output_file}")
    return True


def main():
    # 加载默认配置
    config = load_default_config()
    default_seg_model = config.get("models", {}).get("segment_model_path")
    default_cls_model = config.get("models", {}).get("classify_model_path")
    default_brands = config.get("brands", [])

    parser = argparse.ArgumentParser(description="视频广告打码工具")
    parser.add_argument(
        "--videos", nargs="+", required=True, help="需要处理的视频文件列表"
    )
    parser.add_argument(
        "--output-path", default="./output", help="输出目录 (默认: ./output)"
    )
    parser.add_argument(
        "--ad-seg-model-path",
        default=default_seg_model,
        help="YOLO 广告分割模型路径 (默认: 从 default.json 读取)",
    )
    parser.add_argument(
        "--ad-cls-model-path",
        default=default_cls_model,
        help="CNN 广告分类模型路径 (默认: 从 default.json 读取)",
    )
    parser.add_argument(
        "--mask-brands",
        nargs="+",
        default=default_brands,
        help="需要打码的品牌列表 (默认: 从 default.json 读取)",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="YOLO 检测置信度阈值 (默认: 0.5)",
    )
    parser.add_argument(
        "--blur-strength", type=int, default=51, help="模糊强度 (默认: 51)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="调试模式: 显示 YOLO 检测框(绿色) 和 CNN 分类结果(橙色)",
    )

    args = parser.parse_args()

    # 验证必要参数
    if not args.ad_seg_model_path:
        print("❌ 未指定 YOLO 分割模型路径 (--ad-seg-model-path)")
        print("   提示: 可在 default.json 中配置 models.segment_model_path")
        return
    if not args.ad_cls_model_path:
        print("❌ 未指定 CNN 分类模型路径 (--ad-cls-model-path)")
        print("   提示: 可在 default.json 中配置 models.classify_model_path")
        return
    if not args.mask_brands:
        print("❌ 未指定需要打码的品牌 (--mask-brands)")
        print("   提示: 可在 default.json 中配置 brands 列表")
        return

    # 设备配置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("🎬 视频广告打码工具")
    print("=" * 60)
    print(f"📹 视频数量: {len(args.videos)}")
    print(f"🎯 目标品牌: {', '.join(args.mask_brands)}")
    print(f"📂 输出目录: {args.output_path}")
    print(f"🖥️  设备: {device}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(args.output_path, exist_ok=True)

    # 加载 YOLO 分割模型
    print("\n📦 加载 YOLO 分割模型...")
    if not os.path.exists(args.ad_seg_model_path):
        print(f"❌ 模型不存在: {args.ad_seg_model_path}")
        return
    seg_model = YOLO(args.ad_seg_model_path)
    print("✅ YOLO 模型加载成功")

    # 加载 CNN 分类模型
    print("\n📦 加载 CNN 分类模型...")
    if not os.path.exists(args.ad_cls_model_path):
        print(f"❌ 模型不存在: {args.ad_cls_model_path}")
        return

    # 从检查点中自动检测类别数
    checkpoint = torch.load(args.ad_cls_model_path, map_location=device)
    if "backbone.fc.4.weight" in checkpoint:
        num_classes_in_checkpoint = checkpoint["backbone.fc.4.weight"].shape[0]
        print(f"🔍 检测到模型有 {num_classes_in_checkpoint} 个类别")
    else:
        print("⚠️  无法从检查点检测类别数，使用 classes-list.txt")
        num_classes_in_checkpoint = None

    # 加载类别列表
    print("\n📋 加载类别列表...")
    classes = load_classes_list(args.ad_cls_model_path)

    # 验证类别数是否匹配
    if num_classes_in_checkpoint is not None:
        if len(classes) != num_classes_in_checkpoint:
            print(f"⚠️  警告: classes-list.txt 有 {len(classes)} 个类别，但模型有 {num_classes_in_checkpoint} 个")
            print(f"   使用模型的实际类别数 ({num_classes_in_checkpoint})")
            # 截断或填充类别列表以匹配模型
            if len(classes) > num_classes_in_checkpoint:
                classes = classes[:num_classes_in_checkpoint]
            else:
                classes.extend([f"class_{i}" for i in range(len(classes), num_classes_in_checkpoint)])

    print(f"✅ 共 {len(classes)} 个类别: {classes}")

    # 创建模型并加载权重
    cls_model = AdClassifier(num_classes=len(classes)).to(device)
    cls_model.load_state_dict(checkpoint)
    cls_model.eval()
    print("✅ CNN 模型加载成功")

    # 数据预处理
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    # 验证目标品牌
    valid_brands = [
        b for b in args.mask_brands if b.lower() in [c.lower() for c in classes]
    ]
    invalid_brands = [
        b for b in args.mask_brands if b.lower() not in [c.lower() for c in classes]
    ]

    if invalid_brands:
        print(f"\n⚠️  未知品牌 (将被忽略): {invalid_brands}")
    if not valid_brands:
        print("❌ 没有有效的目标品牌!")
        return

    print(f"\n🎯 有效目标品牌: {valid_brands}")

    # 处理视频
    print("\n" + "=" * 60)
    for video in args.videos:
        if not os.path.exists(video):
            print(f"❌ 视频不存在: {video}")
            continue
        process_video(
            video,
            args.output_path,
            seg_model,
            cls_model,
            classes,
            valid_brands,
            device,
            transform,
            args.conf_threshold,
            args.blur_strength,
            args.debug,
        )

    print("\n✅ 全部处理完成!")


if __name__ == "__main__":
    main()
