#!/usr/bin/env python3
"""
广告分类器 - 使用 YOLO 分割 + SIFT/OCR 或 CNN 分类

使用方法:
方式一: SIFT + OCR 分类 (默认)
python basic_classifier.py \\
    --seg-model-path {yolo_model_path} \\
    --videos {video1} {video2} ... \\
    --brands {brand1} {brand2} ... \\
    --out-path {output_path}

方式二: CNN 分类
python basic_classifier.py \\
    --seg-model-path {yolo_model_path} \\
    --videos {video1} {video2} ... \\
    --use-cnn {cnn_model_dir} \\
    --out-path {output_path}

参数说明:
    seg-model-path: 用于广告位置识别分割的 YOLO 模型
    videos: 需要处理的视频文件列表
    brands: 需要区分的品牌名称列表 (SIFT/OCR模式需要，需在 brand_images 目录下有对应文件夹)
    use-cnn: CNN模型目录 (包含 ad_classifier.pt 和 classes-list.txt)，使用后不再进行 SIFT/OCR 分类
    out-path: 输出文件夹 (默认: ./basic_classified_yyyymmddhhmm)

实现逻辑:
1. 使用 YOLO 模型对视频进行广告位置识别分割，切片暂存到 {out-path}/temp_patch
2. 按照品牌列表，在 {out-path} 下创建各品牌文件夹 + other 目录
3. 使用 SIFT/OCR 或 CNN 对切片进行分类，放入对应文件夹
"""

import os
import sys
import cv2
import shutil
import argparse
import numpy as np
import warnings
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

warnings.filterwarnings("ignore")


class AdClassifier(nn.Module):
    """基于 ResNet18 的广告分类器 (与训练时一致)"""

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


def load_classes_list(model_dir: str) -> list:
    """从模型目录加载类别列表"""
    classes_file = os.path.join(model_dir, "classes-list.txt")

    if not os.path.exists(classes_file):
        raise FileNotFoundError(f"找不到类别列表文件: {classes_file}")

    with open(classes_file, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    return classes


def load_cnn_model(model_dir: str, device: torch.device) -> tuple:
    """
    加载 CNN 模型

    Args:
        model_dir: CNN模型目录 (包含 ad_classifier.pt 和 classes-list.txt)
        device: 计算设备

    Returns:
        tuple: (model, classes, transform)
    """
    # 加载类别列表
    classes = load_classes_list(model_dir)

    # 加载模型
    model_path = os.path.join(model_dir, "ad_classifier.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    model = AdClassifier(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 预处理变换
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    return model, classes, transform


def match_brand_cnn(
    patch: np.ndarray,
    model: nn.Module,
    classes: list,
    transform,
    device: torch.device,
    cls_threshold: float = 0.9,
) -> tuple:
    """
    使用 CNN 进行品牌分类

    Args:
        patch: BGR 图像 (numpy array)
        model: CNN 模型
        classes: 类别列表
        transform: 预处理变换
        device: 计算设备
        cls_threshold: 分类置信度阈值，低于此值归类为 "other"

    Returns:
        tuple: (brand_name, confidence)
    """
    try:
        # BGR -> RGB -> PIL Image
        rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # 预处理
        tensor = transform(pil_img).unsqueeze(0).to(device)

        # 推理
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

        brand = classes[predicted.item()]
        conf = confidence.item()

        # 如果置信度低于阈值，归类为 "other"
        if conf < cls_threshold:
            brand = "other"

        return (brand, conf)
    except Exception:
        return ("other", 0.0)


def edit_distance(s1: str, s2: str) -> int:
    """计算编辑距离 (Levenshtein)"""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1

    return dp[m][n]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="广告分类器 - YOLO 分割 + SIFT 特征匹配",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--seg-model-path",
        type=str,
        default=None,
        help="YOLO 分割模型路径 (如 models/v10/weights/best.pt)",
    )
    parser.add_argument("--videos", nargs="+", default=None, help="视频文件列表")
    parser.add_argument(
        "--classify",
        type=str,
        default=None,
        help="跳过 YOLO 分割，从指定目录重新分类已有切片 (用于算法优化后重新实验)",
    )
    parser.add_argument(
        "--brands",
        nargs="+",
        default=None,
        help="需要分类的品牌名称列表 (SIFT/OCR模式必须指定)",
    )
    parser.add_argument(
        "--use-cnn",
        nargs="+",
        type=str,
        default=None,
        help="CNN模型目录列表 (每个目录包含 ad_classifier.pt 和 classes-list.txt)，使用后不再进行 SIFT/OCR 分类",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default=None,
        help="输出目录 (默认: ./basic_classified_yyyymmddhhmm)",
    )
    parser.add_argument(
        "--brand-images-dir",
        type=str,
        default="./brand_images",
        help="品牌参考图片目录",
    )
    parser.add_argument(
        "--conf-threshold", type=float, default=0.1, help="YOLO 检测置信度阈值"
    )
    parser.add_argument(
        "--sift-threshold",
        type=float,
        default=0.7,
        help="SIFT 匹配比率阈值 (Lowe's ratio test)",
    )
    parser.add_argument(
        "--min-matches", type=int, default=8, help="最小匹配点数量 (RANSAC inliers)"
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=25,
        help="每隔多少帧处理一次 (默认25帧≈每秒1帧)",
    )
    parser.add_argument(
        "--use-ocr",
        action="store_true",
        default=True,
        help="使用 PaddleOCR 进行文字识别辅助分类 (默认启用)",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="禁用 OCR，仅使用 SIFT 匹配",
    )
    parser.add_argument(
        "--ocr-threshold",
        type=float,
        default=0.6,
        help="OCR 文字匹配相似度阈值 (0.0-1.0)",
    )
    parser.add_argument(
        "--exclude-brands",
        nargs="*",
        default=None,
        help="OCR 排除品牌列表（如 bet365 bwin），检测到这些品牌时不归类为目标品牌",
    )
    parser.add_argument(
        "--cls-threshold",
        type=float,
        default=0.9,
        help="CNN 分类置信度阈值，低于此值归类为 other (默认: 0.9)",
    )

    return parser.parse_args()


def load_brand_references(brand_images_dir: str, brands: list) -> dict:
    """
    加载品牌参考图片的 SIFT 特征

    Returns:
        dict: {brand_name: [(keypoints, descriptors, image_path), ...]}
    """
    sift = cv2.SIFT_create()
    brand_features = {}

    for brand in brands:
        brand_path = os.path.join(brand_images_dir, brand)
        if not os.path.exists(brand_path):
            print(f"⚠️  警告: 品牌 {brand} 的参考图片目录不存在: {brand_path}")
            continue

        brand_features[brand] = []

        # 遍历品牌目录下的所有图片
        for img_file in os.listdir(brand_path):
            if img_file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                img_path = os.path.join(brand_path, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    print(f"⚠️  警告: 无法读取图片 {img_path}")
                    continue

                keypoints, descriptors = sift.detectAndCompute(img, None)

                if descriptors is not None and len(descriptors) > 0:
                    brand_features[brand].append((keypoints, descriptors, img_path))

        print(f"✅ 品牌 {brand}: 加载了 {len(brand_features[brand])} 张参考图片")

    return brand_features


def match_brand_sift(
    patch: np.ndarray,
    brand_features: dict,
    sift_threshold: float,
    min_matches: int = 6,
    min_inliers: int = 5,
) -> tuple:
    """
    使用 SIFT 特征匹配 + RANSAC 几何验证判断切片属于哪个品牌
    (来自 match_v4_v5.py 的改进算法)

    Returns:
        tuple: (brand_name, inliers_count) 或 ("other", 0)
    """
    sift = cv2.SIFT_create()

    # 转换为灰度图
    if len(patch.shape) == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = patch

    # 提取切片的 SIFT 特征
    kp_patch, desc_patch = sift.detectAndCompute(gray, None)

    if desc_patch is None or len(kp_patch) < 4:
        return ("other", 0)

    # 使用 FLANN 匹配器
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    best_brand = "other"
    best_inliers = 0

    for brand, features_list in brand_features.items():
        for kp_ref, desc_ref, img_path in features_list:
            if desc_ref is None or len(desc_ref) < 2:
                continue

            try:
                matches = flann.knnMatch(desc_ref, desc_patch, k=2)
            except cv2.error:
                continue

            # Lowe's ratio test
            good_matches = []
            for m_n in matches:
                if len(m_n) == 2:
                    m, n = m_n
                    if m.distance < sift_threshold * n.distance:
                        good_matches.append(m)

            if len(good_matches) < min_matches:
                continue

            # RANSAC 几何验证 (Homography)
            src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(
                -1, 1, 2
            )
            dst_pts = np.float32(
                [kp_patch[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            try:
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
                if mask is not None:
                    inliers = int(mask.sum())
                    if inliers > best_inliers:
                        best_inliers = inliers
                        if best_inliers >= min_inliers:
                            best_brand = brand
            except cv2.error:
                continue

    if best_inliers < min_inliers:
        return ("other", best_inliers)

    return (best_brand, best_inliers)


def fuzzy_match_ocr(text: str, brand: str, max_distance: int = 2) -> tuple:
    """
    使用编辑距离进行模糊匹配（来自 match_v4_v5.py）

    Args:
        text: OCR 识别的文字
        brand: 目标品牌名
        max_distance: 最大允许编辑距离

    Returns:
        tuple: (是否匹配, 编辑距离)
    """
    text = text.lower().strip()
    brand = brand.lower().strip()

    # 生成品牌名的变体（用于匹配部分可见的情况）
    variants = [brand]
    if len(brand) >= 4:
        variants.extend(
            [
                brand[:-1],  # 去掉最后一个字符
                brand[1:],  # 去掉第一个字符
                brand[:-2],  # 去掉最后两个字符
                brand[1:-1],  # 去掉首尾
            ]
        )

    # 1. 精确子串匹配
    for variant in variants:
        if len(variant) >= 3 and variant in text:
            return True, 0

    # 2. 编辑距离模糊匹配
    for i in range(len(text)):
        for length in range(3, len(brand) + 2):  # 检查不同长度的子串
            if i + length <= len(text):
                substr = text[i : i + length]
                for variant in variants:
                    if len(variant) >= 3:
                        dist = edit_distance(substr, variant)
                        if dist <= max_distance:
                            return True, dist

    return False, -1


def match_brand_ocr(
    patch: np.ndarray, brands: list, ocr_engine, max_distance: int = 2
) -> tuple:
    """
    使用 OCR 识别切片中的文字，匹配品牌名称（使用编辑距离模糊匹配）

    Returns:
        tuple: (brand_name, edit_distance) 或 ("other", -1)
    """
    try:
        # OCR 识别
        result = ocr_engine.ocr(patch, cls=True)

        if result is None or len(result) == 0:
            return ("other", -1)

        # 提取所有识别到的文字
        all_text = ""
        for line in result:
            if line is None:
                continue
            for item in line:
                if item and len(item) >= 2:
                    text = item[1][0]  # 识别的文字
                    all_text += " " + text

        all_text = all_text.strip()

        if not all_text:
            return ("other", -1)

        # 尝试匹配每个品牌（使用编辑距离）
        for brand in brands:
            matched, dist = fuzzy_match_ocr(all_text, brand, max_distance)
            if matched:
                return (brand, dist)

        return ("other", -1)

    except Exception:
        return ("other", -1)


def check_ocr_exclusion(patch: np.ndarray, ocr_engine, exclude_brands: list) -> tuple:
    """
    检查图片中是否包含排除的品牌名称
    用于过滤 SIFT 误匹配

    Args:
        patch: 图片
        ocr_engine: PaddleOCR 引擎
        exclude_brands: 需要排除的品牌列表（由命令行参数传入）

    Returns:
        tuple: (是否应排除, 检测到的排除品牌)
    """
    if not exclude_brands:
        return (False, None)

    try:
        result = ocr_engine.ocr(patch, cls=True)
        if result is None or len(result) == 0:
            return (False, None)

        all_text = ""
        for line in result:
            if line is None:
                continue
            for item in line:
                if item and len(item) >= 2:
                    all_text += " " + item[1][0]

        all_text = all_text.lower().strip()

        # 检查是否包含排除品牌
        for ex_brand in exclude_brands:
            if ex_brand.lower() in all_text:
                return (True, ex_brand)

        return (False, None)

    except Exception:
        return (False, None)


def extract_patches_from_video(
    video_path: str,
    model: YOLO,
    output_dir: str,
    conf_threshold: float,
    frame_interval: int,
) -> list:
    """
    从视频中提取广告切片

    Returns:
        list: 切片文件路径列表
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = Path(video_path).stem

    patches = []
    frame_idx = 0
    patch_idx = 0

    pbar = tqdm(
        total=total_frames // frame_interval, desc=f"处理 {video_name}", unit="帧"
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # YOLO 推理
            results = model(frame, conf=conf_threshold, verbose=False)

            for result in results:
                if result.masks is None:
                    continue

                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes.xyxy.cpu().numpy()

                for i, (mask, box) in enumerate(zip(masks, boxes)):
                    # 获取边界框
                    x1, y1, x2, y2 = map(int, box)

                    # 确保边界在图像范围内
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(frame.shape[1], x2)
                    y2 = min(frame.shape[0], y2)

                    if x2 - x1 < 20 or y2 - y1 < 20:
                        continue

                    # 提取切片
                    patch = frame[y1:y2, x1:x2].copy()

                    # 保存切片
                    patch_filename = (
                        f"{video_name}_f{frame_idx:06d}_p{patch_idx:03d}.jpg"
                    )
                    patch_path = os.path.join(output_dir, patch_filename)
                    cv2.imwrite(patch_path, patch)

                    patches.append(patch_path)
                    patch_idx += 1

            pbar.update(1)

        frame_idx += 1

    pbar.close()
    cap.release()

    return patches


def classify_patches(
    patch_paths: list,
    brand_features: dict,
    output_dir: str,
    brands: list,
    sift_threshold: float,
    min_matches: int,
    use_ocr: bool = False,
    ocr_engine=None,
    ocr_threshold: float = 0.6,
    exclude_brands: list = None,
) -> dict:
    """
    对所有切片进行分类 (SIFT + OCR 双重验证)

    Returns:
        dict: {brand: [patch_paths]}
    """
    # 创建输出目录
    for brand in brands + ["other"]:
        brand_dir = os.path.join(output_dir, brand)
        os.makedirs(brand_dir, exist_ok=True)

    results = {brand: [] for brand in brands + ["other"]}

    desc = "SIFT+OCR 分类" if use_ocr else "SIFT 分类"

    for patch_path in tqdm(patch_paths, desc=desc, unit="片"):
        patch = cv2.imread(patch_path)
        if patch is None:
            continue

        # 方法 1: SIFT 匹配 + RANSAC 几何验证
        # 高置信度: ≥8 inliers, 中等置信度: ≥5 inliers
        sift_brand_high, sift_inliers = match_brand_sift(
            patch, brand_features, sift_threshold, min_matches=6, min_inliers=8
        )
        sift_brand_medium, _ = match_brand_sift(
            patch,
            brand_features,
            sift_threshold,
            min_matches=4,
            min_inliers=min_matches,
        )

        # 方法 2: OCR 匹配 (如果启用)
        ocr_brand_strict = "other"
        ocr_brand_medium = "other"
        if use_ocr and ocr_engine is not None:
            # 严格 OCR: 精确匹配 (编辑距离=0)
            ocr_brand_strict, dist = match_brand_ocr(patch, brands, ocr_engine, 0)
            if dist > 0:
                ocr_brand_strict = "other"
            # 中等 OCR: 模糊匹配 (编辑距离≤2)
            ocr_brand_medium, _ = match_brand_ocr(patch, brands, ocr_engine, 2)

        # ========== 决策逻辑 (OCR 优先) ==========
        # OCR 识别品牌文字比 SIFT 图像匹配更可靠
        # 当 OCR 和 SIFT 结果冲突时，信任 OCR

        brand = "other"

        if use_ocr:
            # 优先级 1: OCR 精确匹配 (编辑距离=0)
            if ocr_brand_strict != "other":
                brand = ocr_brand_strict
            # 优先级 2: OCR 模糊匹配 (编辑距离≤2)
            elif ocr_brand_medium != "other":
                brand = ocr_brand_medium
            # 优先级 3: 高 SIFT 内点 (≥8)，仅当 OCR 无法识别时
            elif sift_brand_high != "other":
                brand = sift_brand_high
            # 优先级 4: 中等 SIFT 内点
            elif sift_brand_medium != "other":
                brand = sift_brand_medium
        else:
            # 仅 SIFT 模式：高内点优先
            if sift_brand_high != "other":
                brand = sift_brand_high
            else:
                brand = sift_brand_medium

        # 移动文件到对应目录
        dest_dir = os.path.join(output_dir, brand)
        dest_path = os.path.join(dest_dir, os.path.basename(patch_path))

        # 如果源文件和目标文件不同，才移动
        if os.path.abspath(patch_path) != os.path.abspath(dest_path):
            shutil.move(patch_path, dest_path)

        results[brand].append(dest_path)

    return results


def collect_patches_from_directory(source_dir: str, brands: list) -> list:
    """
    从已分类的目录中收集所有切片路径 (用于重新分类)

    Returns:
        list: 所有切片的路径列表
    """
    all_patches = []

    # 遍历所有品牌目录 + other 目录
    for subdir in brands + ["other"]:
        subdir_path = os.path.join(source_dir, subdir)
        if not os.path.exists(subdir_path):
            continue

        for img_file in os.listdir(subdir_path):
            if img_file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                all_patches.append(os.path.join(subdir_path, img_file))

    return all_patches


def classify_patches_cnn(
    patch_paths: list,
    output_dir: str,
    cnn_classifiers: dict,
    classes: list,
    transform,
    device: torch.device,
    cls_threshold: float = 0.9,
) -> dict:
    """
    使用多个 CNN 二分类器对所有切片进行分类

    Args:
        patch_paths: 切片图片路径列表
        output_dir: 输出目录
        cnn_classifiers: {brand_name: (model, model_classes, transform)}
        classes: 输出类别列表 (所有品牌 + other)
        transform: 预处理变换
        device: 计算设备
        cls_threshold: 分类置信度阈值

    Returns:
        dict: {brand: [patch_paths]}
    """
    # 创建输出目录
    for brand in classes:
        brand_dir = os.path.join(output_dir, brand)
        os.makedirs(brand_dir, exist_ok=True)

    results = {brand: [] for brand in classes}

    for patch_path in tqdm(patch_paths, desc="CNN 分类", unit="片"):
        patch = cv2.imread(patch_path)
        if patch is None:
            continue

        # 使用多个二分类器进行分类
        best_brand = "other"
        best_conf = 0.0

        for brand_name, (model, model_classes, _) in cnn_classifiers.items():
            brand, conf = match_brand_cnn(
                patch, model, model_classes, transform, device, cls_threshold
            )
            # 如果分类结果是该品牌(非 other)且置信度更高
            if brand.lower() != "other" and conf > best_conf:
                best_brand = brand_name
                best_conf = conf

        # 移动文件到对应目录
        dest_dir = os.path.join(output_dir, best_brand)
        dest_path = os.path.join(dest_dir, os.path.basename(patch_path))

        # 如果源文件和目标文件不同，才移动
        if os.path.abspath(patch_path) != os.path.abspath(dest_path):
            shutil.move(patch_path, dest_path)

        results[best_brand].append(dest_path)

    return results


def main():
    args = parse_args()

    # 检查参数有效性
    is_reclassify_mode = args.classify is not None
    is_cnn_mode = args.use_cnn is not None

    if not is_reclassify_mode:
        # 正常模式：需要 YOLO 模型和视频
        if args.seg_model_path is None:
            print("❌ 错误: 需要指定 --seg-model-path (或使用 --classify 进行重新分类)")
            sys.exit(1)
        if args.videos is None or len(args.videos) == 0:
            print("❌ 错误: 需要指定 --videos (或使用 --classify 进行重新分类)")
            sys.exit(1)

    # 检查 CNN 模式或 SIFT/OCR 模式的参数
    if not is_cnn_mode:
        # SIFT/OCR 模式：需要 brands 参数
        if args.brands is None or len(args.brands) == 0:
            print(
                "❌ 错误: SIFT/OCR 模式需要指定 --brands (或使用 --use-cnn 进行 CNN 分类)"
            )
            sys.exit(1)

    # 创建输出目录
    if args.out_path is None:
        if is_reclassify_mode:
            # 重新分类模式：默认就地分类
            output_dir = args.classify
        else:
            timestamp = datetime.now().strftime("%Y%m%d%H%M")
            output_dir = f"./basic_classified_{timestamp}"
    else:
        output_dir = args.out_path

    print("=" * 60)
    print("🚀 广告分类器")
    print("=" * 60)

    if is_reclassify_mode:
        # 重新分类模式
        print(f"� 模式: 重新分类")
        print(f"📂 源目录: {args.classify}")
    else:
        print(f"📦 YOLO 模型: {args.seg_model_path}")
        print(f"🎬 视频数量: {len(args.videos)}")

    if is_cnn_mode:
        print(f"🤖 分类模式: CNN")
        print(f"📂 CNN 模型目录: {args.use_cnn}")
    else:
        print(f"🏷️  品牌列表: {', '.join(args.brands)}")
    print(f"📂 输出目录: {output_dir}")
    print("=" * 60)

    # 设置计算设备 (用于 CNN 模式)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # CNN 模式：加载 CNN 模型(支持多个)
    cnn_classifiers = {}  # {brand_name: (model, classes, transform)}
    cnn_classes = []  # 所有品牌 + other
    cnn_transform = None
    if is_cnn_mode:
        print(f"\\n📥 加载 CNN 模型...")
        for model_dir in args.use_cnn:
            if not os.path.exists(model_dir):
                print(f"   ⚠️  CNN 模型目录不存在: {model_dir}")
                continue
            try:
                model, classes, transform = load_cnn_model(model_dir, device)
                # 获取品牌名 (非 'other' 的类别)
                brand_name = None
                for c in classes:
                    if c.lower() != "other":
                        brand_name = c
                        break
                if brand_name:
                    cnn_classifiers[brand_name] = (model, classes, transform)
                    if brand_name not in cnn_classes:
                        cnn_classes.append(brand_name)
                    print(f"   ✅ {brand_name}")
                cnn_transform = transform  # 共用变换
            except Exception as e:
                print(f"   ❌ 加载失败 {model_dir}: {e}")

        if not cnn_classifiers:
            print("❌ 没有成功加载任何 CNN 分类器!")
            sys.exit(1)

        # 确保 other 在 cnn_classes 中
        if "other" not in cnn_classes:
            cnn_classes.insert(0, "other")

        print(
            f"✅ CNN 模型加载成功，{len(cnn_classifiers)} 个分类器，输出类别: {cnn_classes}"
        )

    # SIFT/OCR 模式：加载品牌参考图片
    brand_features = None
    if not is_cnn_mode:
        print("\n📥 加载品牌参考图片...")
        brand_features = load_brand_references(args.brand_images_dir, args.brands)
        if not brand_features:
            print("❌ 没有有效的品牌参考图片")
            sys.exit(1)

    if is_reclassify_mode:
        # 重新分类模式：从已有目录收集切片
        print(f"\n📂 从 {args.classify} 收集已有切片...")
        # 根据模式决定使用哪个品牌列表
        brands_for_collect = cnn_classes if is_cnn_mode else args.brands
        all_patches = collect_patches_from_directory(args.classify, brands_for_collect)
        print(f"✅ 找到 {len(all_patches)} 个切片")

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

    else:
        # 正常模式：从视频提取切片
        temp_patch_dir = os.path.join(output_dir, "temp_patch")
        os.makedirs(temp_patch_dir, exist_ok=True)

        # 加载 YOLO 模型
        print("\n📥 加载 YOLO 模型...")
        if not os.path.exists(args.seg_model_path):
            print(f"❌ 模型文件不存在: {args.seg_model_path}")
            sys.exit(1)
        model = YOLO(args.seg_model_path)

        # 从视频中提取广告切片
        print("\n🎬 从视频中提取广告切片...")
        all_patches = []
        for video_path in args.videos:
            if not os.path.exists(video_path):
                print(f"⚠️  视频不存在: {video_path}")
                continue
            patches = extract_patches_from_video(
                video_path,
                model,
                temp_patch_dir,
                args.conf_threshold,
                args.frame_interval,
            )
            all_patches.extend(patches)
            print(f"   {video_path}: 提取了 {len(patches)} 个切片")

        print(f"\n✅ 共提取 {len(all_patches)} 个广告切片")

    # 根据模式进行分类
    if is_cnn_mode:
        # CNN 分类模式
        print(f"\\n🔍 使用 CNN 进行品牌分类...")
        results = classify_patches_cnn(
            all_patches,
            output_dir,
            cnn_classifiers,
            cnn_classes,
            cnn_transform,
            device,
            args.cls_threshold,
        )
    else:
        # SIFT/OCR 分类模式
        # 初始化 OCR 引擎 (如果启用)
        ocr_engine = None
        # 处理 --no-ocr 参数
        if args.no_ocr:
            args.use_ocr = False

        if args.use_ocr:
            print("\n📥 加载 PaddleOCR 引擎...")
            try:
                from paddleocr import PaddleOCR

                ocr_engine = PaddleOCR(use_textline_orientation=True, lang="en")
                print("✅ PaddleOCR 加载成功")
            except ImportError:
                print("⚠️  PaddleOCR 未安装，回退到仅 SIFT 模式")
                print("   安装命令: pip install paddlepaddle paddleocr")
                args.use_ocr = False

        # 使用 SIFT (+ OCR) 进行分类
        method = "SIFT + OCR" if args.use_ocr else "SIFT"
        print(f"\n🔍 使用 {method} 进行品牌分类...")
        results = classify_patches(
            all_patches,
            brand_features,
            output_dir,
            args.brands,
            args.sift_threshold,
            args.min_matches,
            use_ocr=args.use_ocr,
            ocr_engine=ocr_engine,
            ocr_threshold=args.ocr_threshold,
            exclude_brands=args.exclude_brands,
        )

    # 清理临时目录 (仅在正常模式下)
    if not is_reclassify_mode:
        temp_patch_dir = os.path.join(output_dir, "temp_patch")
        if os.path.exists(temp_patch_dir):
            print(f"\n🧹 清理临时目录: {temp_patch_dir}")
            shutil.rmtree(temp_patch_dir)

    # 打印统计结果
    print("\n" + "=" * 60)
    print("📊 分类结果统计")
    print("=" * 60)
    for brand, paths in results.items():
        print(f"   {brand}: {len(paths)} 张")
    print("=" * 60)
    print(f"✅ 分类完成！结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
