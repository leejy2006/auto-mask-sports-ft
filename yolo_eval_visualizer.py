"""
yolo_eval_visualizer.py - YOLO 分割模型可视化验证工具

功能:
    1. 从视频中提取指定帧
    2. 使用 YOLO 分割模型检测广告区域
    3. 可视化分割结果 (检测框 + 分割掩码)
    4. 输出为图片或视频，方便人工验证正确率

用法:
    # 单帧验证
    python yolo_eval_visualizer.py --video video.mp4 --frame 100

    # 多帧验证
    python yolo_eval_visualizer.py --video video.mp4 --frames 100 200 300

    # 帧范围验证
    python yolo_eval_visualizer.py --video video.mp4 --frame-range 0 1000 50

    # 验证整个视频 (每 10 帧采样一次，输出为视频)
    python yolo_eval_visualizer.py --video video.mp4 --interval 10 --output-video

    # 验证整个视频 (每 5 帧采样一次，输出图片)
    python yolo_eval_visualizer.py --video video.mp4 --interval 5

    # 验证所有帧
    python yolo_eval_visualizer.py --video video.mp4 --all
"""

import argparse
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm


# 创建彩色调色板用于不同掩码
def create_colormap(num_colors=10):
    """创建用于显示不同分割区域的彩色调色板"""
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 品红
        (0, 255, 255),  # 青色
        (255, 128, 0),  # 橙色
        (128, 0, 255),  # 紫色
        (255, 128, 128), # 浅红
        (128, 255, 128), # 浅绿
    ]
    return colors[:num_colors]


def visualize_yolo_result(frame, results, conf_threshold=0.0, show_mask=True, show_box=True, frame_number=None):
    """
    可视化 YOLO 分割结果

    Args:
        frame: 原始帧 (BGR)
        results: YOLO 检测结果
        conf_threshold: 置信度阈值
        show_mask: 是否显示分割掩码
        show_box: 是否显示边界框
        frame_number: 当前帧号

    Returns:
        visualization_img: 可视化后的图像 (BGR)
        detection_count: 检测到的广告数量
    """
    vis_frame = frame.copy()
    colors = create_colormap()

    detection_count = 0

    for result in results:
        if result.masks is None:
            continue

        masks_data = result.masks.data.cpu().numpy()  # (N, H, W)
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else None
        confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else None

        for i, mask in enumerate(masks_data):
            # 检查置信度
            if confs is not None and confs[i] < conf_threshold:
                continue

            detection_count += 1
            color = colors[detection_count % len(colors)]

            # 获取边界框坐标
            if boxes is not None:
                x1, y1, x2, y2 = map(int, boxes[i])
            else:
                # 从掩码计算边界框
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                y1, y2 = np.where(rows)[0][[0, -1]] if np.any(rows) else (0, mask.shape[0])
                x1, x2 = np.where(cols)[0][[0, -1]] if np.any(cols) else (0, mask.shape[1])
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 绘制分割掩码 (半透明)
            if show_mask:
                # 将掩码调整到原图尺寸
                mask_resized = cv2.resize(
                    mask.astype(np.uint8),
                    (x2 - x1, y2 - y1),
                    interpolation=cv2.INTER_NEAREST
                )

                # 创建彩色掩码层
                mask_overlay = vis_frame[y1:y2, x1:x2].copy()
                mask_indices = mask_resized > 0

                # BGR 格式混合颜色
                for c in range(3):
                    mask_overlay[:, :, c] = np.where(
                        mask_indices,
                        (mask_overlay[:, :, c] * 0.5 + color[c] * 0.5).astype(np.uint8),
                        mask_overlay[:, :, c]
                    )

                vis_frame[y1:y2, x1:x2] = mask_overlay

            # 绘制边界框
            if show_box:
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

                # 添加检测标签
                conf_value = confs[i] if confs is not None else 0.0
                label = f"#{detection_count}: {conf_value:.2f}"

                # 标签背景
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    vis_frame,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w, y1),
                    color,
                    -1
                )

                # 标签文字
                cv2.putText(
                    vis_frame,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

    # 添加信息叠加层
    info_lines = [
        f"Detections: {detection_count}",
    ]
    if frame_number is not None:
        info_lines.insert(0, f"Frame: {frame_number}")

    for idx, line in enumerate(info_lines):
        y_pos = 30 + idx * 30
        cv2.putText(
            vis_frame,
            line,
            (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    return vis_frame, detection_count


def create_comparison_view(original_frame, vis_frame, frame_idx, video_name):
    """创建对比视图 (原始 | 可视化)"""
    h, w = original_frame.shape[:2]

    # 创建分隔线
    divider = np.ones((h, 4, 3), dtype=np.uint8) * 255

    # 拼接图像
    comparison = np.hstack([original_frame, divider, vis_frame])

    # 添加标签
    cv2.putText(comparison, "Original", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "YOLO Detection", (w + 20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # 添加帧信息
    frame_info = f"{video_name} - Frame {frame_idx}"
    cv2.putText(comparison, frame_info, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    return comparison


def extract_and_visualize_frame(
    video_path,
    seg_model,
    frame_idx,
    output_path,
    conf_threshold=0.1,
    show_comparison=False,
    show_mask=True,
    show_box=True
):
    """提取指定帧并可视化 YOLO 检测结果"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return False, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 设置帧位置
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"❌ 无法读取帧 {frame_idx} (总帧数: {total_frames})")
        return False, 0

    # YOLO 检测
    results = seg_model(frame, conf=conf_threshold, verbose=False)

    # 可视化
    vis_frame, detection_count = visualize_yolo_result(
        frame, results, conf_threshold, show_mask, show_box
    )

    # 保存结果
    video_name = Path(video_path).stem
    os.makedirs(output_path, exist_ok=True)

    if show_comparison:
        # 保存对比图
        comparison = create_comparison_view(frame, vis_frame, frame_idx, video_name)
        output_file = os.path.join(output_path, f"{video_name}_frame_{frame_idx:06d}_compare.jpg")
        cv2.imwrite(output_file, comparison)

        # 同时保存单独的可视化图
        output_file_vis = os.path.join(output_path, f"{video_name}_frame_{frame_idx:06d}_vis.jpg")
        cv2.imwrite(output_file_vis, vis_frame)
    else:
        # 只保存可视化图
        output_file = os.path.join(output_path, f"{video_name}_frame_{frame_idx:06d}_vis.jpg")
        cv2.imwrite(output_file, vis_frame)

    return True, detection_count


def process_video_to_images(
    video_path,
    seg_model,
    frame_indices,
    output_path,
    conf_threshold=0.1,
    show_comparison=False,
    show_mask=True,
    show_box=True
):
    """处理多帧并保存为图片"""
    video_name = Path(video_path).stem
    success_count = 0
    total_detections = 0

    print(f"\n📹 处理视频: {video_name}")
    print(f"   待处理帧数: {len(frame_indices)}")

    for frame_idx in tqdm(frame_indices, desc="处理帧"):
        success, det_count = extract_and_visualize_frame(
            video_path, seg_model, frame_idx, output_path,
            conf_threshold, show_comparison, show_mask, show_box
        )
        if success:
            success_count += 1
            total_detections += det_count

    print(f"\n✅ 批量处理完成: {success_count}/{len(frame_indices)} 帧成功")
    print(f"   总共检测到 {total_detections} 个广告区域")
    return success_count, total_detections


def process_video_to_video(
    video_path,
    seg_model,
    output_path,
    conf_threshold=0.1,
    interval=1,
    show_mask=True,
    show_box=True,
    output_video_name=None
):
    """处理整个视频并输出为视频文件"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return False, {}

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_name = Path(video_path).stem

    # 输出文件名
    if output_video_name is None:
        output_video_name = f"{video_name}_yolo_eval.mp4"

    output_file = os.path.join(output_path, output_video_name)
    os.makedirs(output_path, exist_ok=True)

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    # 统计信息
    frame_stats = {}  # {frame_idx: detection_count}
    total_detections = 0
    frames_with_detections = 0

    # 计算需要处理的帧
    frames_to_process = range(0, total_frames, interval)
    print(f"\n📹 处理视频: {video_name}")
    print(f"   总帧数: {total_frames}, 采样间隔: {interval}, 待处理: {len(frames_to_process)} 帧")

    pbar = tqdm(total=total_frames, desc="处理视频", unit="帧")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 是否需要处理当前帧
        should_process = (frame_idx % interval == 0)

        if should_process:
            results = seg_model(frame, conf=conf_threshold, verbose=False)
            vis_frame, detection_count = visualize_yolo_result(
                frame, results, conf_threshold, show_mask, show_box, frame_idx
            )
            frame_stats[frame_idx] = detection_count
            total_detections += detection_count
            if detection_count > 0:
                frames_with_detections += 1
        else:
            vis_frame = frame

        out.write(vis_frame)
        pbar.update(1)
        frame_idx += 1

    pbar.close()
    cap.release()
    out.release()

    print(f"\n✅ 视频处理完成!")
    print(f"   输出文件: {output_file}")
    print(f"   总检测数: {total_detections}")
    print(f"   有检测的帧: {frames_with_detections}/{len(frames_to_process)}")

    return True, frame_stats


def main():
    parser = argparse.ArgumentParser(description="YOLO 分割模型可视化验证工具")
    parser.add_argument("--video", required=True, help="视频文件路径")

    # 帧选择参数 (互斥)
    frame_group = parser.add_mutually_exclusive_group()
    frame_group.add_argument("--frame", type=int, help="指定单帧 (从 0 开始)")
    frame_group.add_argument("--frames", nargs="+", type=int, help="指定多帧")
    frame_group.add_argument("--frame-range", nargs=3, type=int, metavar=("START", "END", "STEP"),
                           help="帧范围: 起始帧 结束帧 步长")
    frame_group.add_argument("--interval", type=int, default=1,
                           help="采样间隔 (每 N 帧处理一次，默认 1=处理所有帧)")
    frame_group.add_argument("--all", action="store_true",
                           help="处理所有帧 (等同于 --interval 1)")

    # 模型参数
    parser.add_argument("--seg-model-path", default="./models/ad_segment_models/v11.pt",
                       help="YOLO 分割模型路径")
    parser.add_argument("--conf", type=float, default=0.1,
                       help="检测置信度阈值 (默认: 0.1)")

    # 输出参数
    parser.add_argument("--output", default="./eval_output", help="输出目录 (默认: ./eval_output)")
    parser.add_argument("--output-video", action="store_true",
                       help="输出为视频文件而不是图片")
    parser.add_argument("--compare", action="store_true",
                       help="生成对比图 (原始 | YOLO)，仅对图片输出有效")

    # 显示参数
    parser.add_argument("--no-mask", action="store_true", help="不显示分割掩码")
    parser.add_argument("--no-box", action="store_true", help="不显示边界框")

    args = parser.parse_args()

    # 确定处理模式
    if args.all:
        interval = 1
        output_as_video = True
    elif args.interval is not None:
        interval = args.interval
        output_as_video = args.output_video
    elif args.frame is not None or args.frames is not None or args.frame_range is not None:
        # 图片模式
        output_as_video = False
        interval = None
    else:
        # 默认：interval=1 输出视频
        interval = 1
        output_as_video = True

    # 收集要处理的帧 (仅图片模式)
    frame_indices = []
    if not output_as_video:
        if args.frame is not None:
            frame_indices = [args.frame]
        elif args.frames is not None:
            frame_indices = args.frames
        elif args.frame_range is not None:
            start, end, step = args.frame_range
            frame_indices = list(range(start, end + 1, step))

        # 去重并排序
        frame_indices = sorted(set(frame_indices))

    print("=" * 60)
    print("🔍 YOLO 分割模型可视化验证工具")
    print("=" * 60)
    print(f"📹 视频: {args.video}")
    print(f"📂 输出目录: {args.output}")
    print(f"📊 置信度阈值: {args.conf}")
    print(f"🎬 输出模式: {'视频' if output_as_video else '图片'}")

    if output_as_video:
        print(f"🔢 采样间隔: 每 {interval} 帧")
    else:
        print(f"🎯 待处理帧: {len(frame_indices)} 帧")
    print("=" * 60)

    # 加载模型
    print("\n📦 加载 YOLO 分割模型...")
    if not os.path.exists(args.seg_model_path):
        print(f"❌ 模型不存在: {args.seg_model_path}")
        return

    seg_model = YOLO(args.seg_model_path)
    print("✅ YOLO 模型加载成功")

    # 处理
    if output_as_video:
        process_video_to_video(
            args.video,
            seg_model,
            args.output,
            args.conf,
            interval,
            not args.no_mask,
            not args.no_box
        )
    else:
        process_video_to_images(
            args.video,
            seg_model,
            frame_indices,
            args.output,
            args.conf,
            args.compare,
            not args.no_mask,
            not args.no_box
        )

    print("\n✅ 全部处理完成!")


if __name__ == "__main__":
    main()
