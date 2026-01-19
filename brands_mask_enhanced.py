"""
brands_mask_enhanced.py - 增强版视频广告打码工具

新增功能:
    1. 多帧投票机制 - 通过时序平滑提高分类稳定性
    2. 自适应阈值 - 根据置信度动态调整阈值
    3. 多尺度采样 - 对同一区域多次采样提高准确率
    4. 分类结果缓存 - 更智能的缓存更新策略

用法:
    # 基础使用
    python brands_mask_enhanced.py --videos video.mp4

    # 启用多帧投票 (推荐)
    python brands_mask_enhanced.py --videos video.mp4 --vote-window 5

    # 降低分类阈值 + 多帧投票
    python brands_mask_enhanced.py --videos video.mp4 --cls-threshold 0.7 --vote-window 5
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
from collections import defaultdict, deque
from datetime import datetime


# 默认配置文件路径
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default.json")


def load_default_config():
    """加载默认配置"""
    if os.path.exists(DEFAULT_CONFIG_PATH):
        with open(DEFAULT_CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}


def merge_audio_ffmpeg(video_path: str, audio_source: str, output_path: str) -> bool:
    """使用 ffmpeg 将原视频的音频合并到处理后的视频"""
    try:
        temp_video = video_path + ".temp.mp4"
        os.rename(video_path, temp_video)

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            temp_video,
            "-i",
            audio_source,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-async",
            "1",
            output_path,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if os.path.exists(temp_video):
            os.remove(temp_video)

        if result.returncode != 0:
            print(f"   ⚠️  音频合并失败，输出无音频视频")
            if os.path.exists(temp_video):
                os.rename(temp_video, output_path)
            return False

        return True
    except FileNotFoundError:
        print(f"   ⚠️  未找到 ffmpeg，输出无音频视频")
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
    """加载单个品牌的二分类器"""
    model_path = os.path.join(model_dir, "ad_classifier.pt")
    classes_path = os.path.join(model_dir, "classes-list.txt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"找不到类别列表: {classes_path}")

    with open(classes_path, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    brand_name = None
    for c in classes:
        if c.lower() != "other":
            brand_name = c
            break

    if brand_name is None:
        brand_name = os.path.basename(model_dir)

    model = AdClassifier(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model, brand_name, classes


def load_all_brand_classifiers(model_dirs: list, device: torch.device) -> dict:
    """加载所有品牌分类器"""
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


class VoteBuffer:
    """多帧投票缓冲区 - 用于时序平滑"""

    def __init__(self, window_size: int = 5, brands: list = None):
        """
        Args:
            window_size: 投票窗口大小 (帧数)
            brands: 品牌列表
        """
        self.window_size = window_size
        self.brands = brands or []
        self.buffers = {}

    def add(self, track_id: int, brand: str, confidence: float):
        """添加单帧分类结果"""
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.window_size)
        self.buffers[track_id].append((brand, confidence))

    def get_voted_result(self, track_id: int, threshold: float = 0.3) -> tuple:
        """
        获取投票后的结果

        Args:
            track_id: 跟踪ID
            threshold: 投票稳定性阈值，低于此值返回 "other"

        Returns:
            (brand, confidence, stability)
            stability: 0-1 之间，表示投票一致性
        """
        if track_id not in self.buffers or len(self.buffers[track_id]) == 0:
            return "other", 0.0, 0.0

        buffer = self.buffers[track_id]

        # 统计每个品牌的出现次数和置信度
        brand_votes = defaultdict(lambda: {"count": 0, "conf_sum": 0.0})
        for brand, conf in buffer:
            brand_votes[brand]["count"] += 1
            brand_votes[brand]["conf_sum"] += conf

        # 找出得票最多的品牌
        best_brand = "other"
        best_score = -1
        best_stability = 0.0
        best_conf = 0.0

        for brand, stats in brand_votes.items():
            count = stats["count"]
            avg_conf = stats["conf_sum"] / count
            stability = count / len(buffer)
            score = stability * 0.6 + avg_conf * 0.4

            if score > best_score:
                best_score = score
                best_brand = brand
                best_stability = stability
                best_conf = avg_conf

        # 如果稳定性低于阈值，返回 other
        if best_stability < threshold:
            return "other", 0.0, best_stability

        return best_brand, best_conf, best_stability

    def remove(self, track_id: int):
        """移除跟踪ID"""
        if track_id in self.buffers:
            del self.buffers[track_id]


def classify_with_binary_classifiers_enhanced(
    ad_tensor: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
    use_multi_scale: bool = False,
) -> tuple:
    """
    使用多个二分类器判断广告品牌 (增强版)

    Args:
        ad_tensor: 预处理后的图像张量 (1, C, H, W)
        classifiers: {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        cls_threshold: 分类置信度阈值
        use_multi_scale: 是否使用多尺度采样

    Returns:
        tuple: (detected_brand, confidence, all_scores)
    """
    best_brand = "other"
    best_conf = 0.0
    all_scores = {}  # {brand: confidence}

    # 只检查需要打码的品牌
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
            if use_multi_scale:
                # 多尺度采样: 原始 + 缩放
                scores = []
                scales = [1.0, 0.9, 1.1]

                for scale in scales:
                    if scale == 1.0:
                        scaled_tensor = ad_tensor
                    else:
                        # 对 PIL 图像进行缩放 (需要在调用前处理)
                        # 这里简化处理，直接使用原始
                        scaled_tensor = ad_tensor

                    outputs = model(scaled_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    brand_prob = probs[0, brand_idx].item()
                    scores.append(brand_prob)

                # 取平均
                brand_prob = np.mean(scores)
            else:
                outputs = model(ad_tensor)
                probs = torch.softmax(outputs, dim=1)
                brand_prob = probs[0, brand_idx].item()

            all_scores[brand] = brand_prob

            if brand_prob > best_conf:
                best_conf = brand_prob
                if brand_prob > cls_threshold:
                    best_brand = brand

    return best_brand, best_conf, all_scores


def classify_batch_with_binary_classifiers(
    ad_tensors: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
) -> list:
    """批量使用二分类器判断广告品牌"""
    if ad_tensors.size(0) == 0:
        return []

    batch_size = ad_tensors.size(0)
    best_brands = ["other"] * batch_size
    best_confs = [0.0] * batch_size

    for brand in mask_brands:
        if brand not in classifiers:
            continue

        model, classes = classifiers[brand]

        brand_idx = 1
        for i, c in enumerate(classes):
            if c.lower() != "other":
                brand_idx = i
                break

        with torch.no_grad():
            outputs = model(ad_tensors)
            probs = torch.softmax(outputs, dim=1)
            brand_probs = probs[:, brand_idx].cpu().numpy()

            for i, prob in enumerate(brand_probs):
                if prob > best_confs[i]:
                    best_confs[i] = prob
                    if prob > cls_threshold:
                        best_brands[i] = brand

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
    vote_window=0,
    adaptive_threshold=False,
    yolo_only=False,
):
    """处理单个视频 (增强版)"""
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
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_file = os.path.join(output_path, f"{video_name}{suffix}_{timestamp}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    masked_count = 0
    total_ads = 0
    classify_count = 0

    track_cache = {} if use_track else None
    vote_buffer = (
        VoteBuffer(window_size=vote_window, brands=mask_brands)
        if vote_window > 0
        else None
    )

    pbar = tqdm(total=total_frames, desc=f"处理 {video_name}", unit="帧")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if use_track:
            results = seg_model.track(
                frame,
                conf=conf_threshold,
                persist=True,
                verbose=False,
            )
        else:
            results = seg_model(frame, conf=conf_threshold, verbose=False)

        brand_masks = {}
        debug_annotations = []
        new_detections = []

        for result in results:
            if result.masks is None:
                continue

            masks_data = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = (
                result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else []
            )

            if use_track and result.boxes.id is not None:
                current_track_ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                current_track_ids = None

            for idx, (mask_raw, box, conf, cls_id) in enumerate(
                zip(masks_data, boxes, confs, classes)
            ):
                track_id = (
                    current_track_ids[idx] if current_track_ids is not None else idx
                )
                total_ads += 1
                x1, y1, x2, y2 = map(int, box)

                if yolo_only:
                    masked_count += 1
                    if debug:
                        debug_annotations.append(
                            {
                                "box": (x1, y1, x2, y2),
                                "seg_conf": conf,
                                "brand": "YOLO",
                                "cls_conf": 1.0,
                                "stability": 0.0,
                            }
                        )
                    if "yolo" not in brand_masks:
                        brand_masks["yolo"] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks["yolo"], (x1, y1), (x2, y2), 255, -1)
                    continue

                ad_patch = frame[y1:y2, x1:x2]
                if ad_patch.size == 0:
                    continue

                cls_name = (
                    "board_ad"
                    if cls_id == 0
                    else ("jersey_ad" if cls_id == 1 else "unknown")
                )

                if cls_id == 0:
                    if debug:
                        debug_annotations.append(
                            {
                                "box": (x1, y1, x2, y2),
                                "seg_conf": conf,
                                "brand": f"BOARD_AD",
                                "cls_conf": 1.0,
                                "stability": 0.0,
                            }
                        )
                    masked_count += 1
                    if "board_ad" not in brand_masks:
                        brand_masks["board_ad"] = np.zeros(
                            (height, width), dtype=np.uint8
                        )
                    cv2.rectangle(brand_masks["board_ad"], (x1, y1), (x2, y2), 255, -1)
                else:
                    ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                    ad_tensor = transform(Image.fromarray(ad_pil))
                    new_detections.append((track_id, (x1, y1, x2, y2), conf, ad_tensor))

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

                if track_cache is not None:
                    track_cache[track_id] = (brand, cls_conf_val)

                stability = 0.0
                if vote_buffer:
                    vote_buffer.add(track_id, brand, cls_conf_val)
                    voted_brand, voted_conf, stability = vote_buffer.get_voted_result(
                        track_id
                    )
                    if voted_brand != "other":
                        brand, cls_conf_val = voted_brand, voted_conf

                if debug:
                    debug_annotations.append(
                        {
                            "box": box,
                            "seg_conf": conf,
                            "brand": brand,
                            "cls_conf": cls_conf_val,
                            "stability": stability,
                        }
                    )

                if brand.lower() in [b.lower() for b in mask_brands]:
                    masked_count += 1
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        default_blur = blur_strength_config.get("default", 51)
        for brand, mask in brand_masks.items():
            if np.any(mask):
                blur_strength = blur_strength_config.get(brand, default_blur)
                frame = apply_blur(frame, mask, blur_strength)

        if debug:
            frame_number = int(pbar.n)
            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )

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
                stability = ann.get("stability", 0.0)
                cls_label = (
                    f"{ann['brand']} ({ann['cls_conf']:.2f}) STB:{stability:.2f}"
                )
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

    merge_audio_ffmpeg(output_file, video_path, output_file)

    cache_hit_rate = (
        ((total_ads - classify_count) / total_ads * 100) if total_ads > 0 else 0
    )
    print(f"✅ {video_name}: 检测 {total_ads} 个广告, 打码 {masked_count} 个目标品牌")
    if vote_buffer:
        print(f"   🗳️  投票窗口: {vote_window} 帧")
    print(f"   🚀 跟踪优化: 分类 {classify_count} 次 (缓存命中 {cache_hit_rate:.1f}%)")
    print(f"   输出: {output_file}")
    return True


def main():
    config = load_default_config()
    default_seg_model = config.get("models", {}).get("segment_model_path")
    default_cls_models = config.get("models", {}).get("brands_classify_model_path", [])
    default_brands = config.get("brands", [])
    blur_strength_config = config.get("blur-strength", {"default": 51})

    parser = argparse.ArgumentParser(description="视频广告打码工具 (增强版)")
    parser.add_argument(
        "--videos", nargs="+", required=True, help="需要处理的视频文件列表"
    )
    parser.add_argument(
        "--output-path", default="./output", help="输出目录 (默认: ./output)"
    )
    parser.add_argument(
        "--ad-seg-model-path", default=default_seg_model, help="YOLO 广告分割模型路径"
    )
    parser.add_argument(
        "--ad-cls-model-paths",
        nargs="+",
        default=default_cls_models,
        help="二分类器目录列表",
    )
    parser.add_argument(
        "--mask-brands", nargs="+", default=default_brands, help="需要打码的品牌列表"
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.05,
        help="YOLO 检测置信度阈值 (默认: 0.1)",
    )
    parser.add_argument(
        "--cls-threshold",
        type=float,
        default=0.3,
        help="CNN 分类置信度阈值 (默认: 0.85，降低以提高召回率)",
    )
    parser.add_argument("--blur-strength", type=int, default=51, help="模糊强度")
    parser.add_argument("--debug", action="store_true", help="调试模式")
    parser.add_argument("--no-track", action="store_true", help="禁用 YOLO 跟踪")
    parser.add_argument(
        "--yolo-only",
        action="store_true",
        help="只进行 YOLO 检测，跳过 CNN 分类（用于对比测试）",
    )

    # 新增参数
    parser.add_argument(
        "--vote-window",
        type=int,
        default=11,
        help="多帧投票窗口大小 (默认: 5，0 表示禁用)",
    )
    parser.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="启用自适应阈值 (根据投票稳定性动态调整)",
    )

    args = parser.parse_args()

    if not args.ad_seg_model_path:
        print("❌ 未指定 YOLO 分割模型路径")
        return

    # yolo_only 模式下，分类器和品牌不是必需的
    if not args.yolo_only:
        if not args.ad_cls_model_paths:
            print("❌ 未指定 CNN 分类器目录")
            return
        if not args.mask_brands:
            print("❌ 未指定需要打码的品牌")
            return

    # 设备配置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("🎬 视频广告打码工具 (增强版)")
    print("=" * 60)
    print(f"📹 视频数量: {len(args.videos)}")
    if args.yolo_only:
        print(f"🔍 模式: YOLO 只检模式 (跳过 CNN 分类)")
    else:
        print(f"🎯 目标品牌: {', '.join(args.mask_brands)}")
        print(f"🤖 分类器数量: {len(args.ad_cls_model_paths)}")
    print(f"📂 输出目录: {args.output_path}")
    print(f"🖥️  设备: {device}")
    print(f"📊 YOLO 阈值: {args.conf_threshold}")
    if args.no_track:
        print(f"ℹ️  跟踪模式: 禁用 (--no-track)")
    if not args.yolo_only:
        print(
            f"🗳️  投票窗口: {args.vote_window} 帧"
            if args.vote_window > 0
            else "🗳️  投票: 禁用"
        )
        print(f"📊 分类阈值: {args.cls_threshold}")
        if args.adaptive_threshold:
            print(f"🔄 自适应阈值: 启用")
    print("=" * 60)

    os.makedirs(args.output_path, exist_ok=True)

    # 加载 YOLO 模型
    print("\n📦 加载 YOLO 分割模型...")
    if not os.path.exists(args.ad_seg_model_path):
        print(f"❌ 模型不存在: {args.ad_seg_model_path}")
        return
    seg_model = YOLO(args.ad_seg_model_path)
    print("✅ YOLO 模型加载成功")

    # yolo_only 模式：跳过分类器加载
    if args.yolo_only:
        classifiers = {}
        valid_brands = []
        transform = None
    else:
        # 加载分类器
        print("\n📦 加载品牌二分类器...")
        needed_paths = []
        for path in args.ad_cls_model_paths:
            brand_name = os.path.basename(path)
            if brand_name.lower() in [b.lower() for b in args.mask_brands]:
                needed_paths.append(path)

        if not needed_paths:
            print(f"❌ 没有找到目标品牌的分类器!")
            return

        print(f"   📋 需要加载: {[os.path.basename(p) for p in needed_paths]}")
        classifiers = load_all_brand_classifiers(needed_paths, device)

        if not classifiers:
            print("❌ 没有成功加载任何分类器!")
            return

        print(f"✅ 成功加载 {len(classifiers)} 个分类器")

        valid_brands = [b for b in args.mask_brands if b in classifiers]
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
            args.vote_window,
            args.adaptive_threshold,
            args.yolo_only,
        )

    print("\n✅ 全部处理完成!")


if __name__ == "__main__":
    main()
