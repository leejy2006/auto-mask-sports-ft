# YOLO分割模型独立评估工具

## 功能说明

`yolo_segment_eval.py` 是一个独立的YOLO分割模型评估工具，专门用于评估YOLO模型的检测准确度，不涉及CNN分类。

## 主要功能

1. **独立YOLO检测** - 只运行分割模型，不进行CNN分类
2. **多阈值测试** - 支持同时测试多个置信度阈值
3. **可视化结果** - 生成带mask和边界框的可视化图像
4. **性能统计** - 详细的检测率和处理速度统计
5. **结果保存** - 保存结果帧和统计数据

## 使用方法

### 1. 处理视频文件

```bash
# 基础使用
python yolo_segment_eval.py --input video.mp4 --output ./eval_output

# 测试多个置信度阈值
python yolo_segment_eval.py --input video.mp4 --conf-thresholds 0.1 0.3 0.5 0.7

# 限制处理帧数（快速测试）
python yolo_segment_eval.py --input video.mp4 --max-frames 100

# 指定设备
python yolo_segment_eval.py --input video.mp4 --device cuda
```

### 2. 处理单张图片

```bash
# 基础使用
python yolo_segment_eval.py --input image.jpg --output ./eval_output

# 测试不同阈值
python yolo_segment_eval.py --input image.jpg --conf-thresholds 0.1 0.3 0.5
```

### 3. 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input` | 输入文件路径（必需） | - |
| `--model` | YOLO模型路径 | `./models/ad_segment_models/v11.pt` |
| `--output` | 输出目录 | `./yolo_eval_output` |
| `--conf-thresholds` | 置信度阈值列表 | `[0.1, 0.3, 0.5]` |
| `--device` | 推理设备 | `auto` |
| `--max-frames` | 最大处理帧数 | 全部 |
| `--no-save-frames` | 不保存结果帧 | 保存 |

## 输出结果

### 1. 可视化结果
- **视频**: 每30帧保存一张结果图像
- **图片**: 每个阈值保存一张结果图像
- **格式**: `文件名_conf{阈值}_frame{帧号}.jpg`

### 2. 统计数据
- **JSON文件**: 包含详细的检测统计
- **内容**: 检测率、平均检测数、处理速度等

### 3. 可视化效果
- 🟩 **绿色mask**: board_ad (广告牌)
- 🟦 **蓝色mask**: jersey_ad (球衣广告)
- **边界框**: 显示检测区域
- **标签**: 类别名称 + 置信度

## 评估指标

### 关键指标
1. **检测率** (Detection Rate): 有检测帧数 / 总帧数
2. **平均检测数** (Avg Detections): 总检测数 / 总帧数
3. **处理速度** (FPS): 每秒处理帧数
4. **置信度分布**: 不同阈值下的检测表现

### 示例输出
```
🔍 置信度阈值: 0.1
   总帧数: 1000
   有检测帧数: 850
   检测率: 85.00%
   总检测数: 1200
   平均每帧检测数: 1.20
   平均处理时间: 0.045s
   处理速度: 22.2 FPS
```

## 使用建议

### 1. 评估流程
```bash
# 步骤1: 低阈值测试（检查召回率）
python yolo_segment_eval.py --input video.mp4 --conf-thresholds 0.05 0.1

# 步骤2: 中等阈值测试（平衡精度和召回）
python yolo_segment_eval.py --input video.mp4 --conf-thresholds 0.2 0.3 0.4

# 步骤3: 高阈值测试（检查精度）
python yolo_segment_eval.py --input video.mp4 --conf-thresholds 0.6 0.7 0.8
```

### 2. 快速测试
```bash
# 只处理前100帧，快速评估
python yolo_segment_eval.py --input video.mp4 --max-frames 100 --conf-thresholds 0.1
```

### 3. 详细分析
```bash
# 处理完整视频，保存所有结果帧
python yolo_segment_eval.py --input video.mp4 --conf-thresholds 0.1 0.3 0.5 0.7
```

## 注意事项

1. **模型路径**: 确保YOLO模型文件存在
2. **设备选择**: 自动选择最佳设备，也可手动指定
3. **输出目录**: 会自动创建，无需手动创建
4. **大文件处理**: 使用 `--max-frames` 限制处理量
5. **内存使用**: 高分辨率视频可能需要较多内存

## 故障排除

### 常见问题
1. **模型加载失败**: 检查模型路径是否正确
2. **CUDA内存不足**: 使用 `--device cpu` 或降低分辨率
3. **输出权限错误**: 确保输出目录有写入权限

### 性能优化
1. **GPU加速**: 使用 `--device cuda`
2. **减少输出**: 使用 `--no-save-frames`
3. **限制帧数**: 使用 `--max-frames`

这个工具可以帮助你：
- 评估YOLO模型的检测准确度
- 找到最佳的置信度阈值
- 分析检测失败的原因
- 优化模型性能参数