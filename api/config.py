"""配置管理"""
import os


class Settings:
    """应用配置"""

    # API 配置
    API_HOST: str = os.environ.get("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.environ.get("API_PORT", "5008"))

    # 设备配置
    DEVICE: str = os.environ.get("DEVICE", "auto")

    # 模型路径
    MODELS_PATH: str = os.environ.get("MODELS_PATH", "./models")

    # 队列配置
    QUEUE_SIZE: int = int(os.environ.get("QUEUE_SIZE", "100"))

    # 任务超时
    TASK_TIMEOUT: int = int(os.environ.get("TASK_TIMEOUT", "3600"))


settings = Settings()
