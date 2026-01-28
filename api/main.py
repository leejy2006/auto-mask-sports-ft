"""FastAPI 应用入口"""
from fastapi import FastAPI
from api.routes import router
from api.services.video_processor import get_processor
from api.services.task_manager import task_manager
from api.routes.process import get_queue
from api.config import settings
import logging
from logging.handlers import RotatingFileHandler
import torch
import os

# 确保日志目录存在
os.makedirs(settings.LOG_DIR, exist_ok=True)

# 配置日志
log_file_path = os.path.join(settings.LOG_DIR, settings.LOG_FILE)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # 输出到控制台
        RotatingFileHandler(
            log_file_path,
            maxBytes=settings.LOG_MAX_BYTES,
            backupCount=settings.LOG_BACKUP_COUNT
        )
    ]
)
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

# 创建 FastAPI 应用
app = FastAPI(
    title="视频批量打码服务",
    description="视频广告自动识别和模糊处理 API",
    version="1.0.0"
)

# 包含路由
app.include_router(router)


@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    logger.info("=" * 60)
    logger.info("启动视频批量打码服务...")
    logger.info("=" * 60)

    # 检测设备
    detect_device()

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
    return {
        "service": "视频批量打码服务",
        "version": "1.0.0",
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
