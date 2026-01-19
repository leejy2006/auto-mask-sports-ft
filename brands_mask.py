"""
brands_mask.py - 视频广告打码工具 (多个二分类器版本)

功能:
    1. 使用 YOLO 分割模型识别视频中的广告区域
    2. 使用多个二分类 CNN 分类器识别广告品牌
    3. 对指定品牌的广告进行模糊/打码处理
    4. 输出处理后的视频

用法:
    # 使用默认配置 (从 default.json 读取)
    python brands_mask.py --videos video1.mp4 video2.mp4

    # 自定义配置
    python brands_mask.py \\
        --videos video1.mp4 video2.mp4 \\
        --output-path ./output \\
        --ad-seg-model-path ./models/ad_segment_models/v10.pt \\
        --ad-cls-model-paths ./models/brands/betano ./models/brands/bet365 \\
        --mask-brands betano bet365
"""

import argparse
import json
import os
import subprocess
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from collections import defaultdict


# 默认配置文件路径
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default.json")


def load_default_config():
    """加载默认配置"""
    if os.path.exists(DEFAULT_CONFIG_PATH):
        with open(DEFAULT_CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}


def merge_audio_ffmpeg(video_path: str, audio_source: str, output_path: str) -> bool:
    """
    使用 ffmpeg 将原视频的音频合并到处理后的视频

    Args:
        video_path: 处理后的视频 (无音频)
        audio_source: 原始视频 (提取音频)
        output_path: 最终输出路径

    Returns:
        bool: 是否成功
    """
    try:
        # 临时文件名
        temp_video = video_path + ".temp.mp4"
        os.rename(video_path, temp_video)

        # 使用 ffmpeg 合并: 视频来自处理后的文件，音频来自原始文件
        # 使用 -async 1 确保音频同步
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            temp_video,  # 处理后的视频
            "-i",
            audio_source,  # 原始视频 (取音频)
            "-c:v",
            "copy",  # 视频直接复制
            "-c:a",
            "aac",  # 音频编码为 AAC
            "-map",
            "0:v:0",  # 使用第一个输入的视频
            "-map",
            "1:a:0?",  # 使用第二个输入的音频 (如果存在)
            "-async",
            "1",  # 音频同步
            output_path,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        # 删除临时文件
        if os.path.exists(temp_video):
            os.remove(temp_video)

        if result.returncode != 0:
            # 如果失败，尝试不带音频输出
            print(f"   ⚠️  音频合并失败，输出无音频视频")
            if os.path.exists(temp_video):
                os.rename(temp_video, output_path)
            return False

        return True
    except FileNotFoundError:
        print(f"   ⚠️  未找到 ffmpeg，输出无音频视频")
        # 如果没有 ffmpeg，保留无音频版本
        if os.path.exists(video_path + ".temp.mp4"):
            os.rename(video_path + ".temp.mp4", video_path)
        return False
    except Exception as e:
        print(f"   ⚠️  音频处理错误: {e}")
        return False


class AdClassifier(nn.Module):
    """广告品牌分类器 (二分类版本)"""

    def __init__(self, num_classes=2):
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


def load_brand_classifier(model_dir: str, device: torch.device) -> tuple:
    """
    加载单个品牌的二分类器

    Args:
        model_dir: 模型目录 (包含 ad_classifier.pt 和 classes-list.txt)
        device: 计算设备

    Returns:
        tuple: (model, brand_name) - brand_name 是该分类器对应的品牌
    """
    model_path = os.path.join(model_dir, "ad_classifier.pt")
    classes_path = os.path.join(model_dir, "classes-list.txt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"找不到类别列表: {classes_path}")

    # 读取类别列表 (二分类: [other, brand_name])
    with open(classes_path, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    # 获取品牌名称 (非 other 的那个)
    brand_name = None
    for c in classes:
        if c.lower() != "other":
            brand_name = c
            break

    if brand_name is None:
        brand_name = os.path.basename(model_dir)  # 使用目录名作为品牌名

    # 加载模型
    model = AdClassifier(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model, brand_name, classes


def load_all_brand_classifiers(model_dirs: list, device: torch.device) -> dict:
    """
    加载所有品牌分类器

    Args:
        model_dirs: 模型目录列表
        device: 计算设备

    Returns:
        dict: {brand_name: (model, classes)}
    """
    classifiers = {}

    for model_dir in model_dirs:
        if not os.path.exists(model_dir):
            print(f"   ⚠️  跳过不存在的目录: {model_dir}")
            continue

        try:
            model, brand_name, classes = load_brand_classifier(model_dir, device)
            classifiers[brand_name] = (model, classes)
            print(f"   ✅ {brand_name}")
        except Exception as e:
            print(f"   ❌ 加载失败 {model_dir}: {e}")

    return classifiers


def classify_with_binary_classifiers(
    ad_tensor: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
) -> tuple:
    """
    使用多个二分类器判断广告品牌 (单个图像版本)

    Args:
        ad_tensor: 预处理后的图像张量 (1, C, H, W)
        classifiers: {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        cls_threshold: 分类置信度阈值

    Returns:
        tuple: (detected_brand, confidence) - 如果检测到目标品牌返回品牌名，否则返回 "other"
    """
    best_brand = "other"
    best_conf = 0.0

    # 只检查需要打码的品牌
    for brand in mask_brands:
        if brand not in classifiers:
            continue

        model, classes = classifiers[brand]

        with torch.no_grad():
            outputs = model(ad_tensor)
            probs = torch.softmax(outputs, dim=1)

            # 获取正类(品牌)的概率 (通常 index=1 是品牌，index=0 是 other)
            brand_idx = 1  # 假设 classes = [other, brand]
            for i, c in enumerate(classes):
                if c.lower() != "other":
                    brand_idx = i
                    break

            brand_prob = probs[0, brand_idx].item()

            # 如果该品牌的概率 > 阈值 且是目前最高的，则选择该品牌
            if brand_prob > cls_threshold and brand_prob > best_conf:
                best_brand = brand
                best_conf = brand_prob

    return best_brand, best_conf


def classify_batch_with_binary_classifiers(
    ad_tensors: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
) -> list:
    """
    批量使用二分类器判断广告品牌 (优化版本)

    Args:
        ad_tensors: 预处理后的图像张量批次 (N, C, H, W)
        classifiers: {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        cls_threshold: 分类置信度阈值

    Returns:
        list: [(detected_brand, confidence), ...] 每个广告的分类结果
    """
    if ad_tensors.size(0) == 0:
        return []

    batch_size = ad_tensors.size(0)

    # 初始化结果: 每个广告的最佳品牌和置信度
    best_brands = ["other"] * batch_size
    best_confs = [0.0] * batch_size

    # 对每个品牌分类器进行批量推理
    for brand in mask_brands:
        if brand not in classifiers:
            continue

        model, classes = classifiers[brand]

        # 获取品牌索引
        brand_idx = 1
        for i, c in enumerate(classes):
            if c.lower() != "other":
                brand_idx = i
                break

        with torch.no_grad():
            # 批量推理 - 一次处理所有广告
            outputs = model(ad_tensors)
            probs = torch.softmax(outputs, dim=1)
            brand_probs = probs[:, brand_idx].cpu().numpy()

            # 更新每个广告的最佳结果
            for i, prob in enumerate(brand_probs):
                if prob > cls_threshold and prob > best_confs[i]:
                    best_brands[i] = brand
                    best_confs[i] = prob

    return list(zip(best_brands, best_confs))


def apply_blur(frame, mask, blur_strength=51):
    """对指定区域应用高斯模糊"""
    if blur_strength % 2 == 0:
        blur_strength += 1

    blurred = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    mask = mask.astype(np.float32) / 255.0
    mask = np.expand_dims(mask, axis=2)

    result = frame * (1 - mask) + blurred * mask
    return result.astype(np.uint8)


def process_video(
    video_path,
    output_path,
    seg_model,
    classifiers,
    mask_brands,
    device,
    transform,
    conf_threshold=0.1,
    blur_strength_config=None,
    debug=False,
    cls_threshold=0.9,
    use_track=True,
):
    """处理单个视频 (带目标跟踪优化)

    Args:
        blur_strength_config: dict, 例如 {"default": 70, "96.com": 90}
    """
    # 默认模糊配置
    if blur_strength_config is None:
        blur_strength_config = {"default": 51}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return False

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_name = Path(video_path).stem
    suffix = "_masked_debug" if debug else "_masked"
    output_file = os.path.join(output_path, f"{video_name}{suffix}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    masked_count = 0
    total_ads = 0
    classify_count = 0  # 实际分类次数

    # 跟踪缓存: {track_id: (brand, confidence)}
    track_cache = {} if use_track else None

    pbar = tqdm(total=total_frames, desc=f"处理 {video_name}", unit="帧")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 根据是否启用跟踪选择检测模式
        if use_track:
            results = seg_model.track(
                frame, conf=conf_threshold, persist=True, verbose=False
            )
        else:
            results = seg_model(frame, conf=conf_threshold, verbose=False)

        brand_masks = {}  # {brand: mask} 每个品牌单独的 mask
        debug_annotations = []

        # 需要分类的检测
        new_detections = []  # [(track_id, box, conf, tensor), ...]

        for result in results:
            if result.masks is None:
                continue

            # 跟踪模式需要 track_id
            if use_track and result.boxes.id is None:
                continue

            masks_data = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            # 跟踪模式下获取 track_id
            if use_track:
                track_ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = range(len(boxes))  # 非跟踪模式使用索引作为临时 ID

            for idx, (mask_raw, box, conf) in enumerate(zip(masks_data, boxes, confs)):
                track_id = track_ids[idx] if use_track else idx
                total_ads += 1
                x1, y1, x2, y2 = map(int, box)

                # 跟踪模式检查缓存
                if use_track and track_id in track_cache:
                    brand, cls_conf_val = track_cache[track_id]
                else:
                    # 需要分类
                    ad_patch = frame[y1:y2, x1:x2]
                    if ad_patch.size == 0:
                        continue
                    ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                    ad_tensor = transform(Image.fromarray(ad_pil))
                    new_detections.append((track_id, (x1, y1, x2, y2), conf, ad_tensor))
                    continue  # 稍后批量分类

                # 使用缓存结果处理
                if debug:
                    debug_annotations.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "seg_conf": conf,
                            "brand": brand,
                            "cls_conf": cls_conf_val,
                        }
                    )

                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    # 为每个品牌创建单独的 mask
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        # 批量分类新检测
        if new_detections:
            ad_tensors = torch.stack([d[3] for d in new_detections]).to(device)
            classifications = classify_batch_with_binary_classifiers(
                ad_tensors, classifiers, mask_brands, cls_threshold
            )
            classify_count += len(new_detections)

            for (track_id, box, conf, _), (brand, cls_conf_val) in zip(
                new_detections, classifications
            ):
                x1, y1, x2, y2 = box

                # 跟踪模式下缓存分类结果
                if use_track:
                    track_cache[track_id] = (brand, cls_conf_val)

                if debug:
                    debug_annotations.append(
                        {
                            "box": box,
                            "seg_conf": conf,
                            "brand": brand,
                            "cls_conf": cls_conf_val,
                        }
                    )

                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        # 应用每个品牌的模糊
        default_blur = blur_strength_config.get("default", 51)
        for brand, mask in brand_masks.items():
            if np.any(mask):
                blur_strength = blur_strength_config.get(brand, default_blur)
                frame = apply_blur(frame, mask, blur_strength)

        # 绘制 debug 标注
        if debug:
            for ann in debug_annotations:
                x1, y1, x2, y2 = ann["box"]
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

    # 合并音频
    merge_audio_ffmpeg(output_file, video_path, output_file)

    # 计算跟踪优化效果
    cache_hit_rate = (
        ((total_ads - classify_count) / total_ads * 100) if total_ads > 0 else 0
    )
    print(f"✅ {video_name}: 检测 {total_ads} 个广告, 打码 {masked_count} 个目标品牌")
    print(f"   🚀 跟踪优化: 分类 {classify_count} 次 (缓存命中 {cache_hit_rate:.1f}%)")
    print(f"   输出: {output_file}")
    return True


def process_video_compare(
    video_path,
    output_path,
    seg_model,
    classifiers,
    mask_brands,
    device,
    transform,
    conf_threshold=0.1,
    blur_strength_config=None,
    cls_threshold=0.9,
    use_track=True,
):
    """处理单个视频 - 对比模式 (左:原始, 中:debug, 右:打码)

    Args:
        blur_strength_config: dict, 例如 {"default": 70, "96.com": 90}
    """
    # 默认模糊配置
    if blur_strength_config is None:
        blur_strength_config = {"default": 51}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return False

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_name = Path(video_path).stem
    output_file = os.path.join(output_path, f"{video_name}_compare.mp4")

    # 输出视频宽度 = 3倍原始宽度 + 2个分割线 (4像素宽)
    divider_width = 4
    output_width = width * 3 + divider_width * 2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (output_width, height))

    masked_count = 0
    total_ads = 0
    classify_count = 0  # 实际分类次数

    # 跟踪缓存: {track_id: (brand, confidence)}
    track_cache = {} if use_track else None

    pbar = tqdm(total=total_frames, desc=f"对比模式 {video_name}", unit="帧")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 保留原始帧
        original_frame = frame.copy()

        # 根据是否启用跟踪选择检测模式
        if use_track:
            results = seg_model.track(
                frame, conf=conf_threshold, persist=True, verbose=False
            )
        else:
            results = seg_model(frame, conf=conf_threshold, verbose=False)

        brand_masks = {}  # {brand: mask} 每个品牌单独的 mask
        debug_annotations = []
        new_detections = []  # 需要分类的检测

        for result in results:
            if result.masks is None:
                continue

            if use_track and result.boxes.id is None:
                continue

            masks_data = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            if use_track:
                track_ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = range(len(boxes))

            for idx, (mask_raw, box, conf) in enumerate(zip(masks_data, boxes, confs)):
                track_id = track_ids[idx] if use_track else idx
                total_ads += 1
                x1, y1, x2, y2 = map(int, box)

                # 跟踪模式检查缓存
                if use_track and track_id in track_cache:
                    brand, cls_conf_val = track_cache[track_id]
                else:
                    ad_patch = frame[y1:y2, x1:x2]
                    if ad_patch.size == 0:
                        continue
                    ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                    ad_tensor = transform(Image.fromarray(ad_pil))
                    new_detections.append((track_id, (x1, y1, x2, y2), conf, ad_tensor))
                    continue

                # 使用缓存结果
                debug_annotations.append(
                    {
                        "box": (x1, y1, x2, y2),
                        "seg_conf": conf,
                        "brand": brand,
                        "cls_conf": cls_conf_val,
                    }
                )

                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        # 批量分类新检测
        if new_detections:
            ad_tensors = torch.stack([d[3] for d in new_detections]).to(device)
            classifications = classify_batch_with_binary_classifiers(
                ad_tensors, classifiers, mask_brands, cls_threshold
            )
            classify_count += len(new_detections)

            for (track_id, box, conf, _), (brand, cls_conf_val) in zip(
                new_detections, classifications
            ):
                x1, y1, x2, y2 = box

                if use_track:
                    track_cache[track_id] = (brand, cls_conf_val)

                debug_annotations.append(
                    {
                        "box": box,
                        "seg_conf": conf,
                        "brand": brand,
                        "cls_conf": cls_conf_val,
                    }
                )

                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        # 创建打码帧 (带每个品牌不同的模糊强度)
        masked_frame = original_frame.copy()
        default_blur = blur_strength_config.get("default", 51)
        for brand, mask in brand_masks.items():
            if np.any(mask):
                blur_strength = blur_strength_config.get(brand, default_blur)
                masked_frame = apply_blur(masked_frame, mask, blur_strength)

        # 创建debug帧 (仅标注，不打码)
        debug_frame = original_frame.copy()
        for ann in debug_annotations:
            x1, y1, x2, y2 = ann["box"]
            cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            seg_label = f"SEG: {ann['seg_conf']:.2f}"
            cv2.putText(
                debug_frame,
                seg_label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
            cls_label = f"{ann['brand']} ({ann['cls_conf']:.2f})"
            cv2.putText(
                debug_frame,
                cls_label,
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )

        # 创建分割线 (白色)
        divider = np.ones((height, divider_width, 3), dtype=np.uint8) * 255

        # 拼接三个帧: 原始 | debug | 打码
        compare_frame = np.hstack(
            [
                original_frame,
                divider,
                debug_frame,
                divider,
                masked_frame,
            ]
        )

        # 添加标签
        label_y = 30
        cv2.putText(
            compare_frame,
            "Original",
            (10, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            compare_frame,
            "Debug",
            (width + divider_width + 10, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            compare_frame,
            "Masked",
            (width * 2 + divider_width * 2 + 10, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        out.write(compare_frame)
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    # 合并音频
    merge_audio_ffmpeg(output_file, video_path, output_file)

    # 计算跟踪优化效果
    cache_hit_rate = (
        ((total_ads - classify_count) / total_ads * 100) if total_ads > 0 else 0
    )
    print(f"✅ {video_name}: 检测 {total_ads} 个广告, 打码 {masked_count} 个目标品牌")
    print(f"   🚀 跟踪优化: 分类 {classify_count} 次 (缓存命中 {cache_hit_rate:.1f}%)")
    print(f"   输出: {output_file}")
    return True


def main():
    config = load_default_config()
    default_seg_model = config.get("models", {}).get("segment_model_path")
    default_cls_models = config.get("models", {}).get("brands_classify_model_path", [])
    default_brands = config.get("brands", [])
    blur_strength_config = config.get("blur-strength", {"default": 51})

    parser = argparse.ArgumentParser(description="视频广告打码工具 (多个二分类器版本)")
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
        "--ad-cls-model-paths",
        nargs="+",
        default=default_cls_models,
        help="二分类器目录列表 (默认: 从 default.json 读取 models.brands_classify_model_path)",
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
        default=0.1,
        help="YOLO 检测置信度阈值 (默认: 0.1)",
    )
    parser.add_argument(
        "--blur-strength", type=int, default=51, help="模糊强度 (默认: 51)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="调试模式: 显示 YOLO 检测框(绿色) 和 CNN 分类结果(橙色)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="对比模式: 生成左中右三栏视频 (原始 | Debug | 打码)",
    )
    parser.add_argument(
        "--cls-threshold",
        type=float,
        default=0.9,
        help="CNN 分类置信度阈值 (默认: 0.9)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="禁用 YOLO 跟踪优化，使用逐帧检测模式",
    )

    args = parser.parse_args()

    # 验证必要参数
    if not args.ad_seg_model_path:
        print("❌ 未指定 YOLO 分割模型路径 (--ad-seg-model-path)")
        return
    if not args.ad_cls_model_paths:
        print("❌ 未指定 CNN 分类器目录 (--ad-cls-model-paths)")
        print("   提示: 可在 default.json 中配置 models.brands_classify_model_path")
        return
    if not args.mask_brands:
        print("❌ 未指定需要打码的品牌 (--mask-brands)")
        return

    # 设备配置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("🎬 视频广告打码工具 (多个二分类器版本)")
    print("=" * 60)
    print(f"📹 视频数量: {len(args.videos)}")
    print(f"🎯 目标品牌: {', '.join(args.mask_brands)}")
    print(f"🤖 分类器数量: {len(args.ad_cls_model_paths)}")
    print(f"📂 输出目录: {args.output_path}")
    print(f"🖥️  设备: {device}")
    print("=" * 60)

    os.makedirs(args.output_path, exist_ok=True)

    # 加载 YOLO 分割模型
    print("\n📦 加载 YOLO 分割模型...")
    if not os.path.exists(args.ad_seg_model_path):
        print(f"❌ 模型不存在: {args.ad_seg_model_path}")
        return
    seg_model = YOLO(args.ad_seg_model_path)
    print("✅ YOLO 模型加载成功")

    # 只加载需要的品牌分类器 (根据 mask_brands 过滤)
    print("\n📦 加载品牌二分类器...")

    # 过滤: 只加载 mask_brands 中指定的品牌对应的分类器
    needed_paths = []
    for path in args.ad_cls_model_paths:
        brand_name = os.path.basename(path)  # 目录名即品牌名
        if brand_name.lower() in [b.lower() for b in args.mask_brands]:
            needed_paths.append(path)

    if not needed_paths:
        print(f"❌ 没有找到目标品牌的分类器!")
        print(f"   目标品牌: {args.mask_brands}")
        print(
            f"   可用分类器: {[os.path.basename(p) for p in args.ad_cls_model_paths]}"
        )
        return

    print(f"   📋 需要加载: {[os.path.basename(p) for p in needed_paths]}")
    classifiers = load_all_brand_classifiers(needed_paths, device)

    if not classifiers:
        print("❌ 没有成功加载任何分类器!")
        return

    print(
        f"✅ 成功加载 {len(classifiers)} 个分类器 (共 {len(args.ad_cls_model_paths)} 个可用)"
    )

    # 验证目标品牌
    valid_brands = [b for b in args.mask_brands if b in classifiers]
    invalid_brands = [b for b in args.mask_brands if b not in classifiers]

    if invalid_brands:
        print(f"\n⚠️  未加载分类器的品牌 (将被忽略): {invalid_brands}")
    if not valid_brands:
        print("❌ 没有有效的目标品牌!")
        return

    print(f"\n🎯 有效目标品牌: {valid_brands}")

    # 数据预处理
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    # 处理视频
    print("\n" + "=" * 60)
    for video in args.videos:
        if not os.path.exists(video):
            print(f"❌ 视频不存在: {video}")
            continue

        if args.compare:
            # 对比模式
            process_video_compare(
                video,
                args.output_path,
                seg_model,
                classifiers,
                valid_brands,
                device,
                transform,
                args.conf_threshold,
                blur_strength_config,
                args.cls_threshold,
                not args.no_track,
            )
        else:
            # 普通模式
            process_video(
                video,
                args.output_path,
                seg_model,
                classifiers,
                valid_brands,
                device,
                transform,
                args.conf_threshold,
                blur_strength_config,
                args.debug,
                args.cls_threshold,
                not args.no_track,
            )

    print("\n✅ 全部处理完成!")


if __name__ == "__main__":
    main()
