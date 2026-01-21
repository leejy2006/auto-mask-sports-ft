# 视频批量打码服务 API 设计文档

## 1. 接口规范

### 1.1 处理接口

| 项目 | 说明 |
|------|------|
| HTTP 方法 | POST |
| 调用地址 | `/process` |
| Content-Type | application/json |
| 幂等性 | 通过文件路径保持幂等 |

### 1.2 请求格式

```json
{
  "inputs": [
    "/videos/input1.mp4",
    "/videos/input2.mp4"
  ],
  "force": false
}
```

| 字段 | 类型 | 必选 | 说明 |
|------|------|------|------|
| inputs | Array<String> | Y | 视频文件路径列表（绝对路径） |
| force | Boolean | N | 是否强制重新处理（默认 false），true 时忽略已有输出文件重新处理 |

> **说明**：所有处理参数通过配置文件 `default.json` 设置，请求中不支持动态传参

### 1.3 响应格式

```json
{
  "status": 200,
  "content": "处理完成",
  "data": [
    {
      "input": "/videos/input1.mp4",
      "output": "/videos/input1_masked.mp4",
      "percent": 100,
      "reason": null
    },
    {
      "input": "/videos/input2.mp4",
      "output": "/videos/input2_masked.mp4",
      "percent": 100,
      "reason": null
    }
  ]
}
```

| 字段 | 类型 | 必含 | 说明 |
|------|------|------|------|
| status | Integer | Y | 状态码（200=成功，其他=失败） |
| content | String | Y | 任务执行状态说明 |
| data | Array<Object> | Y | 各视频处理结果详情 |
| data[].input | String | Y | 输入视频文件路径 |
| data[].output | String | Y | 输出视频文件路径 |
| data[].percent | Integer | Y | 处理进度（0-100） |
| data[].reason | String/null | N | 失败原因（成功时为 null） |

## 2. 幂等性设计

### 2.1 任务 ID 生成

```
task_id = md5(file_path)
```

- 相同文件路径 = 相同 task_id
- 已处理的视频会直接返回结果（如果输出文件存在）

**示例：**
```python
# 相同任务
task_id_1 = md5("/videos/test.mp4")
task_id_2 = md5("/videos/test.mp4")
# task_id_1 == task_id_2
```

### 2.2 状态存储

**存储方式**：JSON 文件缓存

```
# 状态文件路径（与视频同目录）
/videos/.task_states/{task_id}.json
```

**状态文件格式**：
```json
{
  "task_id": "md5_hash",
  "status": "pending|processing",
  "input_path": "/videos/test.mp4",
  "output_path": "/videos/test_masked.mp4",
  "percent": 50,
  "reason": null,
  "created_at": 1737456000,
  "updated_at": 1737456300
}
```

**存储规则**：
- 只存储未完成的任务（pending/processing 状态）
- 任务完成（completed/failed）后立即删除状态文件
- 重启服务后自动扫描 `.task_states/` 目录恢复未完成任务
- 与视频文件同位置，便于管理

### 2.3 重复请求处理

1. 检查是否有正在处理的相同任务
2. 如果有，返回当前任务状态
3. 如果没有且已完成，检查输出文件是否存在
   - `force=false`：存在则直接返回完成状态
   - `force=true`：忽略已有输出，重新处理

### 2.4 队列处理

- **串行处理**：同时只处理一个视频
- **排队机制**：多个视频按请求顺序进入队列排队
- **队列限制**：超过 `QUEUE_SIZE` 时拒绝新请求，返回 429 错误
- **状态流转**：pending → processing → completed/failed

## 3. 输出规则

### 3.1 文件命名

```
原文件: /videos/input.mp4
输出:   /videos/input_masked.mp4

原文件: /videos/subdir/video.mov
输出:   /videos/subdir/video_masked.mov
```

- 规则: `{原文件名(无扩展名)}_masked.{原扩展名}`
- 输出目录与输入文件相同目录

### 3.2 覆盖策略

- `force=false`（默认）：输出文件已存在时直接返回，不重新处理
- `force=true`：覆盖已存在的输出文件，重新处理
- 处理失败时保留上次成功的输出（如果有）

## 4. 目录结构

```
auto_mask/
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI 应用入口
│   ├── config.py                # 配置管理
│   ├── routes/
│   │   ├── __init__.py
│   │   └── process.py           # 处理接口
│   ├── services/
│   │   ├── __init__.py
│   │   ├── task_manager.py      # 任务状态管理（幂等核心）
│   │   └── video_processor.py   # 视频处理服务
│   └── models/
│       ├── __init__.py
│       └── schemas.py           # Pydantic 模型
├── brands_mask.py               # 核心处理逻辑（复用）
├── default.json                 # 默认配置
├── models/                      # 模型文件目录
│   ├── ad_segment_models/
│   └── ad_classify_models/
├── Dockerfile
├── requirements-api.txt
└── .dockerignore
```

## 5. 配置说明

### 5.1 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| API_HOST | 0.0.0.0 | API 监听地址 |
| API_PORT | 5000 | API 监听端口 |
| DEVICE | auto | 设备类型 (auto/cuda/mps/cpu) |
| MODELS_PATH | /app/models | 模型文件路径 |
| QUEUE_SIZE | 100 | 任务队列最大长度 |
| TASK_TIMEOUT | 3600 | 任务超时时间（秒） |

### 5.2 default.json 配置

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
  "blur-strength": {
    "default": 51
  },
  "conf_threshold": 0.05,
  "cls_threshold": 0.3,
  "yolo_only": false,
  "vote_window": 11,
  "max_missing_frames": 1,
  "iou_threshold": 0.3,
  "max_displacement": 50
}
```

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| conf_threshold | Float | 0.05 | YOLO 检测置信度阈值 (0-1) |
| cls_threshold | Float | 0.3 | CNN 分类置信度阈值 (0-1) |
| yolo_only | Boolean | false | 是否跳过 CNN 分类，直接全部打码 |
| vote_window | Integer | 11 | 多帧投票窗口大小，0=禁用 |
| max_missing_frames | Integer | 1 | 时序补偿允许的最大缺失帧数 |
| iou_threshold | Float | 0.3 | 时序补偿的 IoU 阈值 |
| max_displacement | Float | 50 | 时序补偿的最大位移限制（像素），0=不限制 |

## 6. Docker 部署

### 6.1 Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 复制应用代码
COPY . .

# 暴露端口
EXPOSE 5000

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "5000"]
```

### 6.2 构建镜像

```bash
# 构建镜像
docker build -t video_mask:1.0.0 .

# 导出镜像（离线环境）
docker save video_mask:1.0.0 | gzip > video_mask-1.0.0.tar.gz

# 传输到目标服务器后加载
gunzip video_mask-1.0.0.tar.gz
docker load < video_mask-1.0.0.tar
```

### 6.3 运行容器

```bash
docker run -d \
  -p 5000:5000 \
  -v /home/security4a/videos:/videos:rw \
  -v ./default.json:/app/default.json:ro \
  -e DEVICE=cuda \
  --gpus all \
  --restart unless-stopped \
  video_mask:1.0.0
```

> **说明**：
> - models 目录已打包在镜像内，无需挂载
> - 视频文件目录需挂载到容器内
> - 配置文件支持外部挂载覆盖

> **说明**：生产环境通过 Helm 包管理镜像和部署

## 7. 调用示例

### 7.1 单个视频处理

**curl**
```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": ["/videos/test.mp4"]
  }'
```

**Python**
```python
import requests

response = requests.post(
    "http://localhost:5000/process",
    json={"inputs": ["/videos/test.mp4"]}
)

result = response.json()
# {
#   "status": 200,
#   "content": "处理完成",
#   "data": [{"input": "/videos/test.mp4", "output": "/videos/test_masked.mp4", "percent": 100, "reason": null}]
# }
```

### 7.2 批量视频处理

**curl**
```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      "/videos/video1.mp4",
      "/videos/video2.mp4",
      "/videos/video3.mp4"
    ]
  }'
```

**Python**
```python
import requests

def process_batch(video_paths):
    response = requests.post(
        "http://localhost:5000/process",
        json={"inputs": video_paths}
    )
    return response.json()

# 使用示例
video_list = [
    "/videos/video1.mp4",
    "/videos/video2.mp4",
    "/videos/video3.mp4"
]
result = process_batch(video_list)
```

### 7.3 强制重新处理

**场景**：配置文件更新后，需要重新处理已有的视频

**curl**
```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": ["/videos/test.mp4"],
    "force": true
  }'
```

**Python**
```python
import requests

def process_video_force(video_path):
    response = requests.post(
        "http://localhost:5000/process",
        json={
            "inputs": [video_path],
            "force": True  # 强制重新处理
        }
    )
    return response.json()
```

### 7.4 轮询进度

```python
import time
import requests

def process_video(video_path, max_wait=600):
    start = time.time()
    while time.time() - start < max_wait:
        resp = requests.post(
            "http://localhost:5000/process",
            json={"inputs": [video_path]}
        )
        result = resp.json()
        percent = result["data"][0]["percent"]
        if percent == 100:
            return result
        print(f"进度: {percent}%")
        time.sleep(5)
    return None
```

## 8. 错误处理

### 8.1 错误码

| status | content | 说明 |
|--------|---------|------|
| 200 | 处理完成 | 全部视频处理成功 |
| 206 | 部分完成 | 部分视频处理成功，部分失败 |
| 400 | 请求参数错误 | inputs 为空或格式错误 |
| 404 | 文件不存在 | 输入视频文件不存在 |
| 429 | 队列已满 | 任务队列已达到上限，请稍后重试 |
| 500 | 处理失败 | 服务器内部错误 |

### 8.2 错误响应示例

```json
{
  "status": 400,
  "content": "请求参数错误",
  "data": [
    {
      "input": "/videos/not_exist.mp4",
      "output": null,
      "percent": 0,
      "reason": "文件不存在"
    }
  ]
}
```

## 9. 性能优化

### 9.1 队列处理

- **串行处理**：同时只处理一个视频，多个视频按请求顺序排队
- **队列限制**：`QUEUE_SIZE` 控制队列最大长度，超过则拒绝请求
- **状态查询**：可通过重复请求查询处理进度

### 9.2 模型加载

- 启动时预加载所有模型到内存
- 避免重复加载，提升处理速度

### 9.3 资源管理

- **状态文件**：任务完成后立即删除，无需定期清理
- **输出文件覆盖**：已存在的输出文件会被覆盖
- **临时文件清理**：处理过程中的临时文件完成后自动删除
