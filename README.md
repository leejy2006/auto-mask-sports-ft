# 广告自动识别和模糊处理系统

> 视频广告自动识别和模糊处理，采用 YOLO + CNN 两阶段检测方案。

## 系统概述

1. **YOLO 分割模型**：检测视频帧中的广告位置（广告牌、球衣广告等）
2. **CNN 分类器**：对检测到的广告区域进行品牌分类（支持多个独立的二分类器）

## 使用方法

### 命令行

```bash
# 基本使用
python brands_mask_enhanced.py --videos video.mp4

# 调试模式（显示检测框）
python brands_mask_enhanced.py --videos video.mp4 --debug

# 对比模式（三栏：原始 | Debug | 打码）
python brands_mask_enhanced.py --videos video.mp4 --compare
```

### API 服务

```bash
# 启动服务
python -m api.main

# 处理视频
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{"inputs": ["/path/to/video.mp4"], "force": false}'
```

## 配置文件

**default.json**
```json
{
  "models": {
    "segment_model_path": "./models/ad_segment_models/v10.pt",
    "brands_classify_model_path": [
      "./models/ad_classify_models/brands/betano",
      "./models/ad_classify_models/brands/bet365"
    ]
  },
  "brands": ["betano", "bet365"],
  "blur-strength": {"default": 70}
}
```

## 项目结构

```
├── brands_mask_enhanced.py    # 主程序（命令行）
├── api/                       # API 服务
│   ├── main.py               # FastAPI 入口
│   ├── routes/               # 路由
│   └── services/             # 业务逻辑
├── models/                    # 模型文件
│   ├── ad_segment_models/    # YOLO 分割模型
│   └── ad_classify_models/   # CNN 分类器
├── train/                     # 训练脚本
│   ├── ad_segmentation/      # YOLO 训练
│   └── ad_classifier/        # CNN 训练
└── default.json              # 配置文件
```

## 依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- PyTorch
- Ultralytics (YOLOv11)
- OpenCV
- FastAPI

## 部署

### Docker 部署

```bash
# 构建镜像
docker build -t registry.cmvideo.cn/operation-dev/scep-auto-mask:${version} .

# 运行容器（基础）
docker run -d \
  -p 5008:5008 \
  registry.cmvideo.cn/operation-dev/scep-auto-mask:${version}

# 运行容器（带环境变量配置）
docker run -d \
  -p 5008:5008 \
  -v /Users/deadlion/Downloads:/home/migu/scep/manager
  registry.cmvideo.cn/operation-dev/scep-auto-mask:${version}
```

**环境变量说明：**

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `API_HOST` | `0.0.0.0` | API 监听地址 |
| `API_PORT` | `5008` | API 端口 |
| `DEVICE` | `auto` | 计算设备：`auto`/`cuda`/`cpu`/`mps` |
| `MODELS_PATH` | `./models` | 模型文件路径 |
| `QUEUE_SIZE` | `100` | 任务队列最大长度 |
| `TASK_TIMEOUT` | `3600` | 任务超时时间（秒） |
| `LOG_DIR` | `./logs` | 日志目录 |
| `LOG_FILE` | `api.log` | 日志文件名 |
| `LOG_MAX_BYTES` | `104857600` | 日志文件最大大小（100MB） |
| `LOG_BACKUP_COUNT` | `5` | 日志文件备份数量 |

### 直接运行

```bash
# 启动 API 服务
python -m api.main
```
