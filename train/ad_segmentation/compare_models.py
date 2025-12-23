#!/usr/bin/env python3
"""
YOLO 模型对比脚本
用于比较不同版本的训练结果 (results.csv)
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import glob


def parse_args():
    parser = argparse.ArgumentParser(description="比较多个 YOLO 模型的训练结果")
    parser.add_argument(
        "versions", nargs="+", help="要比较的版本号或路径 (例如: v5 v6 v7 或 models/v6)"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="metrics/mAP50(M)",
        help="主要比较的指标 (默认: metrics/mAP50(M))",
    )
    parser.add_argument("--save", action="store_true", help="保存对比图表到文件")
    parser.add_argument("--epoch", type=int, default=None, help="指定比较的 Epoch 轮次")
    parser.add_argument(
        "--base", type=str, default=None, help="以指定版本的最新轮次为基准进行比较"
    )
    parser.add_argument(
        "--align", action="store_true", help="以列表第一个版本的最新轮次为基准"
    )
    parser.add_argument(
        "--common",
        action="store_true",
        help="比较所有模型都已完成的最新 Epoch (即最小的最大 Epoch)",
    )
    return parser.parse_args()


def find_results_file(version):
    """查找 results.csv 文件"""
    # 1. 直接是文件路径
    if version.endswith(".csv") and os.path.exists(version):
        return version

    # 2. 可能是目录路径
    if os.path.isdir(version):
        p = os.path.join(version, "results.csv")
        if os.path.exists(p):
            return p

    # 3. 可能是版本号，在当前 models/ 下
    p = os.path.join("models", version, "results.csv")
    if os.path.exists(p):
        return p

    # 4. 可能是版本号，在 ../../models/ad_segment_models/ 下 (兼容 v5)
    p = os.path.join("../../models/ad_segment_models", version, "results.csv")
    if os.path.exists(p):
        return p

    # 5. 可能是版本号，在 train/ad_segmentation/models/ 下 (兼容 v5 的另一位置)
    p = os.path.join("train/ad_segmentation/models", version, "results.csv")
    if os.path.exists(p):
        return p

    return None


def main():
    args = parse_args()

    dfs = {}
    valid_versions = []

    # 1. 加载所有数据
    for v in args.versions:
        csv_path = find_results_file(v)
        if not csv_path:
            print(f"⚠️  找不到版本 {v} 的 results.csv")
            continue

        try:
            df = pd.read_csv(csv_path)
            df.columns = [c.strip() for c in df.columns]
            dfs[v] = df
            valid_versions.append(v)
        except Exception as e:
            print(f"❌ 读取 {v} 出错: {e}")

    if not valid_versions:
        print("没有有效的数据可比较。")
        return

    # 2. 确定比较的 Epoch
    target_epoch = None
    epoch_desc = "Last"

    if args.epoch is not None:
        target_epoch = args.epoch
        epoch_desc = f"Epoch {target_epoch}"
    elif args.base is not None or args.align:
        # 确定基准版本
        base_ver = args.base if args.base else args.versions[0]

        # 获取基准版本的最大 epoch
        if base_ver in dfs:
            target_epoch = int(dfs[base_ver]["epoch"].max())
        else:
            # 如果基准版本不在比较列表中，尝试单独加载
            base_path = find_results_file(base_ver)
            if base_path:
                try:
                    base_df = pd.read_csv(base_path)
                    base_df.columns = [c.strip() for c in base_df.columns]
                    target_epoch = int(base_df["epoch"].max())
                except:
                    print(f"❌ 无法加载基准版本 {base_ver}")
                    return
            else:
                print(f"❌ 找不到基准版本 {base_ver}")
                return

        epoch_desc = f"Epoch {target_epoch} (Base: {base_ver})"

    elif args.common:
        # 找到所有模型都包含的最大 epoch
        min_max_epoch = min(df["epoch"].max() for df in dfs.values())
        target_epoch = int(min_max_epoch)
        epoch_desc = f"Common Epoch {target_epoch}"

    # 如果没有指定 --epoch 也没指定 --common，默认行为是取每个模型的最后一行（已在下方逻辑处理）

    print(f"\nComparing at: {epoch_desc}")
    print(
        f"{'Version':<15} | {'Epoch':<6} | {'Box mAP50':<10} | {'Mask mAP50':<10} | {'Box Loss':<10} | {'Seg Loss':<10}"
    )
    print("-" * 80)

    plt.figure(figsize=(12, 8))

    # 3. 输出表格和绘制图表
    for v in valid_versions:
        df = dfs[v]

        # 确定当前模型要展示的行
        row = None
        if target_epoch is not None:
            # 查找指定 epoch 的行
            rows = df[df["epoch"] == target_epoch]
            if not rows.empty:
                row = rows.iloc[0]
            else:
                # 如果该模型没有跑到这个 epoch
                print(
                    f"{v:<15} | {'N/A':<6} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}"
                )
        else:
            # 默认取最后一行
            row = df.iloc[-1]

        if row is not None:
            print(
                f"{v:<15} | {int(row['epoch']):<6} | {row['metrics/mAP50(B)']:<10.4f} | {row['metrics/mAP50(M)']:<10.4f} | {row['train/box_loss']:<10.4f} | {row['train/seg_loss']:<10.4f}"
            )

        # 绘制曲线
        plt.plot(df["epoch"], df[args.metric], label=f"{v} ({args.metric})")

    plt.title(f"Model Comparison: {args.metric}")
    plt.xlabel("Epoch")
    plt.ylabel(args.metric)
    plt.legend()
    plt.grid(True, alpha=0.3)

    if args.save:
        plt.savefig("comparison.png")
        print(f"\n📊 图表已保存为 comparison.png")
    else:
        try:
            plt.show()  # 在支持 GUI 的环境显示
        except:
            pass  # 忽略无 GUI 环境的报错

    print("\n💡 提示: 使用 --epoch N 指定轮次，或 --common 比较最新共同轮次")


if __name__ == "__main__":
    main()
