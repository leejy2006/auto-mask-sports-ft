#!/usr/bin/env python3
"""
YOLO 广告分割模型训练脚本
使用 YOLOv11 进行广告位置检测（广告牌、球衣广告）
"""

import os
import argparse
from datetime import datetime
from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="训练 YOLO 广告分割模型",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 基础参数
    parser.add_argument(
        "--version",
        "-v",
        type=str,
        default=None,
        help="模型版本号 (例如: v6, v7)，默认为 v_yyyymmddhhmmss 格式",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="yolo11n-seg.pt",
        choices=[
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11m-seg.pt",
            "yolo11l-seg.pt",
            "yolo11x-seg.pt",
            "yolov8n-seg.pt",
            "yolov8s-seg.pt",
            "yolov8m-seg.pt",
        ],
        help="基础模型选择",
    )
    parser.add_argument(
        "--data", "-d", type=str, default="dataset.yaml", help="数据集配置文件路径"
    )

    # 训练参数
    parser.add_argument("--epochs", "-e", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch", "-b", type=int, default=8, help="批次大小")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片尺寸")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="训练设备",
    )

    # 学习率参数
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率")
    parser.add_argument(
        "--patience", type=int, default=20, help="早停耐心值 (无改进的轮数后停止)"
    )

    # 数据增强参数
    parser.add_argument(
        "--mosaic", type=float, default=1.0, help="马赛克增强概率 (0.0-1.0)"
    )
    parser.add_argument(
        "--close-mosaic", type=int, default=10, help="最后 N 轮关闭马赛克增强"
    )
    parser.add_argument(
        "--mixup", type=float, default=0.0, help="MixUp 增强概率 (0.0-1.0)"
    )

    # 其他选项
    parser.add_argument(
        "--resume", type=str, default=None, help="从指定的检查点继续训练 (last.pt 路径)"
    )
    parser.add_argument("--workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument(
        "--no-amp", action="store_true", help="禁用混合精度训练 (默认启用)"
    )

    return parser.parse_args()


def get_version_name(version: str = None) -> str:
    """生成版本名称"""
    if version:
        return version
    return f"v_{datetime.now().strftime('%Y%m%d%H%M%S')}"


def train_segmentation_model(args):
    """训练 YOLO 分割模型"""

    # 生成版本号
    version = get_version_name(args.version)
    output_dir = os.path.join("models", version)

    print("=" * 60)
    print("🚀 开始训练 YOLO 广告分割模型")
    print("=" * 60)
    print(f"📦 基础模型: {args.model}")
    print(f"📁 数据集: {args.data}")
    print(f"🏷️  版本号: {version}")
    print(f"📂 输出目录: {output_dir}")
    print("-" * 60)
    print(f"⚙️  训练轮数: {args.epochs}")
    print(f"⚙️  批次大小: {args.batch}")
    print(f"⚙️  图片尺寸: {args.imgsz}")
    print(f"⚙️  设备: {args.device}")
    print(f"⚙️  初始学习率: {args.lr0}")
    print(f"⚙️  早停耐心值: {args.patience}")
    print("=" * 60)

    # 处理设备参数
    device = args.device
    if device == "auto":
        device = None  # ultralytics 会自动选择

    # 加载模型
    if args.resume:
        print(f"📥 从检查点恢复训练: {args.resume}")
        model = YOLO(args.resume)
    else:
        print(f"📥 加载预训练模型: {args.model}")
        model = YOLO(args.model)

    # 开始训练
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="models",
        name=version,
        patience=args.patience,
        save=True,
        device=device,
        workers=args.workers,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        amp=not args.no_amp,  # 混合精度，--no-amp 禁用
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=0.0,
    )

    print("\n" + "=" * 60)
    print("✅ 训练完成！")
    print("=" * 60)
    print(f"🏆 最佳模型: {output_dir}/weights/best.pt")
    print(f"💾 最后模型: {output_dir}/weights/last.pt")
    print(f"📊 训练结果: {output_dir}/")
    print("=" * 60)

    # 验证模型
    print("\n🔍 开始验证模型...")
    metrics = model.val()

    print("\n📈 验证结果:")
    print(f"   Box  mAP50:    {metrics.box.map50:.4f}")
    print(f"   Box  mAP50-95: {metrics.box.map:.4f}")
    print(f"   Mask mAP50:    {metrics.seg.map50:.4f}")
    print(f"   Mask mAP50-95: {metrics.seg.map:.4f}")

    return results, metrics


def main():
    args = parse_args()

    # 检查数据集配置文件
    if not os.path.exists(args.data):
        print(f"❌ 错误: 数据集配置文件不存在: {args.data}")
        print("请确保 dataset.yaml 文件存在。")
        return

    # 创建输出目录
    os.makedirs("models", exist_ok=True)

    # 开始训练
    results, metrics = train_segmentation_model(args)

    print("\n🎉 训练和验证完成！")
    print("💡 使用训练好的模型进行推理:")
    version = get_version_name(args.version)
    print(f"   model = YOLO('models/{version}/weights/best.pt')")


if __name__ == "__main__":
    main()
