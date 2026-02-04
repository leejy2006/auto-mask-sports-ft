"""FastAPI 应用入口"""
from fastapi import FastAPI
from api.routes import router
from api.services.video_processor import get_processor
from api.services.task_manager import task_manager
from api.routes.process import get_queue
from api.config import settings
import logging
from logging.handlers import RotatingFileHandler
import datetime
import pytz
import torch
import os
import cv2
import cv2
import subprocess
import json

# 自定义日志格式器，使用上海时区
class ShanghaiTimeFormatter(logging.Formatter):
    """自定义日志格式器，使用上海时区 (UTC+8)"""
    def __init__(self, fmt=None, datefmt=None, style='%'):
        super().__init__(fmt, datefmt, style)
        # 设置上海时区
        self.tz = pytz.timezone('Asia/Shanghai')

    def formatTime(self, record, datefmt=None):
        # 将时间转换为上海时区
        ct = datetime.datetime.fromtimestamp(record.created, tz=self.tz)
        if datefmt:
            s = ct.strftime(datefmt)
        else:
            s = ct.strftime("%Y-%m-%d %H:%M:%S")
        return s

# 确保日志目录存在
os.makedirs(settings.LOG_DIR, exist_ok=True)

# 配置日志
log_file_path = os.path.join(settings.LOG_DIR, settings.LOG_FILE)
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# 创建自定义格式器
formatter = ShanghaiTimeFormatter(
    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# 控制台处理器
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# 文件处理器
file_handler = RotatingFileHandler(
    log_file_path,
    maxBytes=settings.LOG_MAX_BYTES,
    backupCount=settings.LOG_BACKUP_COUNT
)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger = logging.getLogger(__name__)


def detect_device():
    """检测当前可用的 torch 设备"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon GPU (MPS)"
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = f"CUDA GPU ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    logger.info(f"检测到设备: {device_name}")
    return device



def check_ffmpeg_support():
    """检测 FFmpeg 是否可用以及是否支持 h264_nvenc"""
    support = {
        "ffmpeg": False,
        "h264_nvenc": False,
        "libx264": False
    }
    
    try:
        # Check if ffmpeg is available
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        if result.returncode == 0:
            support["ffmpeg"] = True
            
        # Check encoders
        result = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
        output = result.stdout
        
        if "h264_nvenc" in output:
            support["h264_nvenc"] = True
        
        if "libx264" in output:
            support["libx264"] = True
            
    except Exception:
        pass
        
    return support

def get_version_info():
    """读取并返回版本信息"""
    version_file = "version_info.json"
    default_info = {"git_commit": "unknown", "build_time": "unknown"}
    
    if os.path.exists(version_file):
        try:
            with open(version_file, "r") as f:
                return json.load(f)
        except Exception:
            return default_info
    return default_info


# 创建 FastAPI 应用
app = FastAPI(
    title="视频批量打码服务",
    description="视频广告自动识别和模糊处理 API",
    version="1.0.0"
)


@app.middleware("http")
async def log_requests(request, call_next):
    """记录请求和响应报文"""
    import uuid
    from fastapi.responses import Response
    from starlette.responses import StreamingResponse
    import json

    request_id = str(uuid.uuid4())[:8]

    # 记录请求
    request_body = b""
    if request.method in ["POST", "PUT", "PATCH"]:
        request_body = await request.body()
        try:
            body_json = request_body.decode("utf-8")
            if len(body_json) > 2000:
                body_json = body_json[:2000] + "...(truncated)"
        except:
            body_json = f"<binary data, {len(request_body)} bytes>"
    else:
        body_json = ""

    request_log = (
        f"[{request_id}] >>> {request.method} {request.url.path} | "
        f"headers={dict(request.headers)}"
    )
    if body_json:
        request_log += f" | body={body_json}"
    logger.info(request_log)

    # 调用下一个处理器
    response = await call_next(request)

    # 获取响应体
    response_body_str = ""

    # 方法1: 直接读取 body 属性
    if hasattr(response, "body") and response.body:
        try:
            if isinstance(response.body, bytes):
                response_body_str = response.body.decode("utf-8")
            elif isinstance(response.body, str):
                response_body_str = response.body
            else:
                response_body_str = str(response.body)
        except Exception as e:
            response_body_str = f"<error: {e}>"

    # 方法2: 对于流式响应，需要读取迭代器
    elif hasattr(response, "body_iterator"):
        try:
            # 收集所有数据块
            chunks = []
            async for chunk in response.body_iterator:
                chunks.append(chunk)
            # 重建响应
            body_bytes = b"".join(chunks)
            response_body_str = body_bytes.decode("utf-8")

            # 创建新的 body_iterator
            async def rebuild_iterator():
                for chunk in chunks:
                    yield chunk

            response.body_iterator = rebuild_iterator()
        except Exception as e:
            response_body_str = f"<streaming, error reading: {e}>"

    # 截断过长的响应
    if len(response_body_str) > 2000:
        response_body_str = response_body_str[:2000] + "...(truncated)"

    response_log = (
        f"[{request_id}] <<< status={response.status_code} | "
        f"headers={dict(response.headers)}"
    )
    if response_body_str:
        response_log += f" | body={response_body_str}"
    else:
        response_log += " | body=<empty>"

    logger.info(response_log)

    # 添加请求ID到响应头
    response.headers["X-Request-ID"] = request_id
    return response

# 包含路由
app.include_router(router)


@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    logger.info("=" * 60)
    logger.info("启动视频批量打码服务...")
    logger.info("=" * 60)

    # 检测设备
    device = detect_device()

    # 检测 FFmpeg 支持
    ffmpeg_support = check_ffmpeg_support()
    
    # 打印版本信息
    version_info = get_version_info()
    logger.info(f"Version: {version_info.get('git_commit', 'unknown')}")
    logger.info(f"BuildTime: {version_info.get('build_time', 'unknown')}")

    if not ffmpeg_support["ffmpeg"]:
        logger.error("❌ 未检测到 FFmpeg! 请确保已安装 ffmpeg 并添加到环境变量。")
        logger.error("   视频生成可能会失败。")
    else:
        logger.info("FFmpegStatus: ✅ 可用")
        
        # 编码器检查
        encoders = []
        if ffmpeg_support["libx264"]:
            encoders.append("libx264 (CPU)")
        if ffmpeg_support["h264_nvenc"]:
            encoders.append("h264_nvenc (NVIDIA GPU)")
            
        if encoders:
            logger.info(f"可用 H.264 编码器: {', '.join(encoders)}")
        else:
            logger.warning("⚠️  未检测到常用 H.264 编码器 (libx264/h264_nvenc)")

        # 结合设备检测给出运行模式建议
        if device.type == "cuda" and ffmpeg_support["h264_nvenc"]:
            logger.info("🚀 运行模式: 全 GPU 加速 (推理+编码)")
        elif device.type == "cuda":
            logger.info("⚠️  运行模式: 混合模式 (GPU推理 + CPU编码)")
        else:
            logger.info("🐢 运行模式: CPU 模式")

    # 预加载模型
    try:
        logger.info("加载模型中...")
        processor = get_processor()
        logger.info(f"模型加载成功，有效品牌: {processor.valid_brands}")
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise

    # 恢复未完成任务
    try:
        recovered = task_manager.recover_all()
        if recovered:
            logger.info(f"恢复 {len(recovered)} 个未完成任务")
            # 获取队列并将恢复的任务添加进去
            task_queue = get_queue()
            for status in recovered:
                # processing 状态的任务需要重置为 pending（服务可能崩溃了）
                if status.status == "processing":
                    task_manager.update(status.input_path, status="pending")
                    logger.info(f"重置 processing 状态为 pending: {status.input_path}")

                if status.status == "pending":
                    # 将 pending 状态的任务添加到队列
                    if task_queue.add(status.input_path):
                        logger.info(f"已添加到队列: {status.input_path}")
                    else:
                        logger.warning(f"队列已满，无法添加: {status.input_path}")
        else:
            logger.info("无未完成任务需要恢复")
    except Exception as e:
        logger.error(f"恢复任务失败: {e}")

    logger.info("=" * 60)
    logger.info("服务启动完成，准备处理请求")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭事件"""
    logger.info("关闭视频批量打码服务...")


@app.get("/")
async def root():
    """根路径"""
    version_info = get_version_info()
    return {
        "service": "视频批量打码服务",
        "version": "1.0.0",
        "git_commit": version_info.get("git_commit", "unknown"),
        "build_time": version_info.get("build_time", "unknown"),
        "status": "running"
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False
    )
