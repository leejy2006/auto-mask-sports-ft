"""视频处理服务"""
import os
import glob
import threading
import logging
from pathlib import Path
from typing import Optional, Callable
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# 导入 brands_mask_enhanced 中的函数（增强版）
from brands_mask_enhanced import (
    load_default_config,
    load_all_brand_classifiers,
    process_video,
    merge_audio_ffmpeg
)


class VideoProcessor:
    """视频处理服务（单例，启动时加载模型）"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self._lock = threading.Lock()

        # 配置
        self.config = load_default_config()
        self.device = self._get_device()

        # 模型
        self.seg_model = None
        self.classifiers = {}
        self.transform = None
        self.valid_brands = []

        # 加载模型
        self._load_models()

    def _get_device(self) -> torch.device:
        """获取设备"""
        device_str = os.environ.get("DEVICE", "auto")
        if device_str == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            elif torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        return torch.device(device_str)

    def _load_models(self) -> None:
        """加载模型"""
        # 分割模型路径
        seg_model_path = self.config.get("models", {}).get("segment_model_path")
        if not seg_model_path or not os.path.exists(seg_model_path):
            raise RuntimeError(f"YOLO 分割模型不存在: {seg_model_path}")

        # 分类器路径列表
        cls_model_paths = self.config.get("models", {}).get("brands_classify_model_path", [])
        if not cls_model_paths:
            raise RuntimeError("未配置品牌分类器路径")

        # 目标品牌
        brands = self.config.get("brands", [])
        if not brands:
            raise RuntimeError("未配置目标品牌")

        # 加载 YOLO 分割模型
        self.seg_model = YOLO(seg_model_path)

        # 加载品牌分类器
        needed_paths = []
        for path in cls_model_paths:
            brand_name = os.path.basename(path)
            if brand_name.lower() in [b.lower() for b in brands]:
                needed_paths.append(path)

        if not needed_paths:
            raise RuntimeError(f"没有找到目标品牌的分类器: {brands}")

        self.classifiers = load_all_brand_classifiers(needed_paths, self.device)

        # 验证目标品牌
        self.valid_brands = [b for b in brands if b in self.classifiers]
        if not self.valid_brands:
            raise RuntimeError("没有有效的目标品牌")

        # 数据预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def get_output_path(self, input_path: str) -> str:
        """获取输出文件路径"""
        video_dir = Path(input_path).parent
        video_name = Path(input_path).stem
        suffix = Path(input_path).suffix
        return str(video_dir / f"{video_name}_masked{suffix}")

    def process(
        self,
        input_path: str,
        force: bool = False,
        progress_callback: Optional[Callable[[int], None]] = None
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """
        处理视频

        Args:
            input_path: 输入视频路径
            force: 是否强制重新处理
            progress_callback: 进度回调函数 callback(percent)

        Returns:
            (success, output_path, error_message)
        """
        logger.info(f"开始处理视频: {input_path}")

        # 检查输入文件
        if not os.path.exists(input_path):
            logger.error(f"文件不存在: {input_path}")
            return False, None, f"文件不存在: {input_path}"

        # 检查输出文件
        output_path = self.get_output_path(input_path)
        if not force and os.path.exists(output_path):
            logger.info(f"输出文件已存在: {output_path}")
            return True, output_path, None

        # 获取配置参数
        conf_threshold = self.config.get("conf_threshold", 0.05)
        cls_threshold = self.config.get("cls_threshold", 0.3)
        blur_strength_config = self.config.get("blur-strength", {"default": 51})
        yolo_only = self.config.get("yolo_only", False)
        vote_window = self.config.get("vote_window", 11)
        max_missing_frames = self.config.get("max_missing_frames", 1)
        iou_threshold = self.config.get("iou_threshold", 0.3)
        max_displacement = self.config.get("max_displacement", 50)

        # 处理视频（输出到视频目录）
        video_dir = Path(input_path).parent
        video_name = Path(input_path).stem

        try:
            logger.info(f"调用 process_video: {input_path}")

            # 调用增强版处理函数
            result = process_video(
                video_path=input_path,
                output_path=str(video_dir),
                seg_model=self.seg_model,
                classifiers=self.classifiers,
                mask_brands=self.valid_brands,
                device=self.device,
                transform=self.transform,
                conf_threshold=conf_threshold,
                blur_strength_config=blur_strength_config,
                debug=False,
                cls_threshold=cls_threshold,
                use_track=False,  # 默认禁用跟踪
                vote_window=vote_window,
                adaptive_threshold=False,
                yolo_only=yolo_only,
                max_missing_frames=max_missing_frames,
                iou_threshold=iou_threshold,
                max_displacement=max_displacement,
            )

            if not result:
                logger.error(f"process_video 返回 False")
                return False, None, "视频处理失败"

            # brands_mask_enhanced 会生成带时间戳的文件名：{video_name}_masked_{timestamp}.mp4
            # 需要找到并重命名为预期的文件名
            pattern = os.path.join(video_dir, f"{video_name}_masked_*.mp4")
            matching_files = glob.glob(pattern)

            if not matching_files:
                logger.error(f"未找到生成的输出文件: {pattern}")
                return False, None, "输出文件未生成"

            # 取最新的文件
            generated_file = max(matching_files, key=os.path.getmtime)
            logger.info(f"生成的文件: {generated_file}")

            # 重命名为预期的文件名
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rename(generated_file, output_path)

            logger.info(f"视频处理成功: {output_path}")
            return True, output_path, None

        except Exception as e:
            logger.error(f"处理异常: {e}", exc_info=True)
            return False, None, f"处理异常: {str(e)}"


# 全局单例
_processor: Optional[VideoProcessor] = None
_processor_lock = threading.Lock()


def get_processor() -> VideoProcessor:
    """获取视频处理器单例"""
    global _processor
    if _processor is None:
        with _processor_lock:
            if _processor is None:
                _processor = VideoProcessor()
    return _processor
