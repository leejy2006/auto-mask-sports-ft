# 安装指南

本项目用于视频广告检测与打码处理。

## 环境要求

- Python 3.10+
- macOS / Linux / Windows
- GPU 可选（支持 CUDA 或 Apple MPS 加速）

## 依赖安装

### 1. 创建虚拟环境（推荐）

```bash
conda create -n auto_mask python=3.12
conda activate auto_mask
```

### 2. 安装 PyTorch

**macOS (Apple Silicon):**
```bash
pip install torch torchvision torchaudio
```

**Linux/Windows (CUDA 11.8):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CPU 版本:**
```bash
pip install torch torchvision torchaudio
```

### 3. 安装其他依赖

```bash
pip install ultralytics    # YOLO 模型
pip install opencv-python  # 视频处理
pip install tqdm           # 进度条
pip install Pillow         # 图像处理
```

### 4. 安装 PaddleOCR（可选，用于训练数据预处理）

```bash
pip install paddlepaddle paddleocr
```

> 注意：PaddleOCR 仅用于 `basic_classifier.py` 的 OCR 辅助分类功能，主程序 `mask.py` 不需要。

## 快速验证

```bash
# 检查 PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# 检查 YOLO
python -c "from ultralytics import YOLO; print('YOLO OK')"

# 检查 OpenCV
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
```

## 一键安装（requirements.txt）

也可以使用 requirements.txt 安装：

```bash
pip install -r requirements.txt
```

## 模型文件

运行前需要确保模型文件存在：

| 模型 | 路径 | 说明 |
|------|------|------|
| YOLO 分割模型 | `./models/ad_segment_models/v10.pt` | 广告区域分割 |
| CNN 分类模型 | `./models/ad_classify_models/v1/ad_classifier.pt` | 品牌分类 |
| 类别列表 | `./models/ad_classify_models/v1/classes-list.txt` | 分类标签映射 |

## 使用方法

```bash
# 基本用法（使用 default.json 配置）
python mask.py --videos video.mp4

# 调试模式
python mask.py --videos video.mp4 --debug

# 完整参数
python mask.py \
    --videos video1.mp4 video2.mp4 \
    --output-path ./output \
    --mask-brands betway bet365 \
    --conf-threshold 0.5 \
    --blur-strength 51
```
