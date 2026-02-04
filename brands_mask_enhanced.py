"""
brands_mask_enhanced.py - 增强版视频广告打码工具

核心功能:
    1. YOLO 分割模型 - 检测视频中的广告区域（球衣广告、场边广告）
    2. CNN 二分类器 - 对检测到的广告进行品牌分类
    3. 多帧投票机制 - 通过时序平滑提高分类稳定性
    4. 时序补偿修复 - 自动修复短时漏检，减少闪烁

用法:
    # 基础使用
    python brands_mask_enhanced.py --videos video.mp4

    # 启用多帧投票 (推荐)
    python brands_mask_enhanced.py --videos video.mp4 --vote-window 11

    # 降低分类阈值 + 多帧投票
    python brands_mask_enhanced.py --videos video.mp4 --cls-threshold 0.3 --vote-window 11

    # 调试模式 (显示检测框和分类结果)
    python brands_mask_enhanced.py --videos video.mp4 --debug
"""

import argparse
import json
import os
import subprocess
import queue
import cv2
import threading
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from collections import defaultdict, deque
import logging
import datetime
import pytz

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

def setup_logging():
    """配置日志，使用上海时区"""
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

# 配置 logger
logger = logging.getLogger(__name__)


def get_video_bitrate(video_path: str) -> tuple:
    """
    使用 ffprobe 读取原视频的码率

    Args:
        video_path: 视频文件路径

    Returns:
        (bitrate_bps, width, height, fps) 码率(比特/秒)、宽度、高度、帧率
        如果读取失败，返回默认值 (6000000, 0, 0, 0)
    """
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=bit_rate,width,height,r_frame_rate,duration",
            "-of", "json",
            video_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)

        if result.returncode != 0:
            return 6000000, 0, 0, 0  # 默认 6Mbps

        data = json.loads(result.stdout)

        if not data.get("streams"):
            return 6000000, 0, 0, 0

        stream = data["streams"][0]

        # 读取码率（比特/秒）
        bitrate = stream.get("bit_rate")
        if bitrate:
            bitrate = int(bitrate)
        else:
            # 如果没有码率信息，尝试从文件大小和时长计算
            duration = stream.get("duration")
            if duration:
                file_size = os.path.getsize(video_path)
                bitrate = int((file_size * 8) / float(duration))
            else:
                bitrate = 6000000  # 默认 6Mbps

        width = int(stream.get("width", 0))
        height = int(stream.get("height", 0))

        # 解析帧率 "30/1" -> 30.0
        fps = 0
        fps_str = stream.get("r_frame_rate")
        if fps_str:
            num, den = fps_str.split("/")
            fps = int(num) // int(den)

        return bitrate, width, height, fps

    except FileNotFoundError:
        # ffprobe 不存在，返回默认值
        return 6000000, 0, 0, 0
    except Exception as e:
        # 其他错误，返回默认值
        return 6000000, 0, 0, 0


# 默认配置文件路径
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "default.json")


def load_default_config():
    """加载默认配置"""
    if os.path.exists(DEFAULT_CONFIG_PATH):
        with open(DEFAULT_CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}


def merge_audio_ffmpeg(video_path: str, audio_source: str, output_path: str) -> bool:
    """
    使用 ffmpeg 将原视频的音频合并到处理后的视频

    音视频同步策略：
    1. 使用 -shortest 确保音视频长度一致（以较短的流为准）
    2. 使用 -af aresample=async=1 确保音频采样率同步
    3. 视频流使用 -c:v copy 不重新编码，保持时间戳
    """
    try:
        temp_video = video_path + ".temp.mp4"
        os.rename(video_path, temp_video)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", temp_video,       # 输入1：处理后的视频（无音频）
            "-i", audio_source,     # 输入2：原视频（含音频）
            "-c:v", "copy",         # 视频流直接复制，不重新编码
            "-c:a", "aac",          # 音频编码为 AAC
            "-map", "0:v:0",        # 使用输入1的视频流
            "-map", "1:a:0?",       # 使用输入2的音频流（?表示可选）
            "-shortest",            # 以最短的流为准，确保音视频长度一致
            "-af", "aresample=async=1:first_pts=0",  # 音频重采样同步
            output_path,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if os.path.exists(temp_video):
            os.remove(temp_video)

        if result.returncode != 0:
            logger.warning("   ⚠️  音频合并失败，输出无音频视频")
            if os.path.exists(temp_video):
                os.rename(temp_video, output_path)
            return False

        return True
    except FileNotFoundError:
        logger.warning("   ⚠️  未找到 ffmpeg，输出无音频视频")
        if os.path.exists(video_path + ".temp.mp4"):
            os.rename(video_path + ".temp.mp4", video_path)
        return False
    except Exception as e:
        logger.warning(f"   ⚠️  音频处理错误: {e}")
        return False


class FFmpegVideoWriter:
    """基于 FFmpeg 的视频写入器，支持 CPU/GPU H264 编码 (优化版: 防阻塞/超时控制 + 非阻塞写入)"""

    # 写入队列大小（帧数），超过此大小会阻塞
    WRITE_QUEUE_SIZE = 30

    def __init__(self, filename, width, height, fps, use_gpu=False, target_bitrate=None):
        self.filename = filename
        self.width = width
        self.height = height
        self.fps = fps
        self.use_gpu = use_gpu
        self.target_bitrate = target_bitrate  # 目标码率（比特/秒），None 表示使用默认值
        self.process = None

        # 非阻塞写入相关
        self._write_queue = queue.Queue(maxsize=self.WRITE_QUEUE_SIZE)
        self._write_thread = None
        self._write_error = None
        self._write_lock = threading.Lock()
        self._stop_requested = False

        self._initialize_process()
        self._start_write_thread()  # 启动写入线程

    def _check_nvenc_available(self):
        """检查是否有可用的 NVIDIA 编码器"""
        try:
            # 简单检查 ffmpeg 是否支持 h264_nvenc
            cmd = ["ffmpeg", "-encoders"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            return "h264_nvenc" in result.stdout
        except Exception:
            return False

    @staticmethod
    def _format_bitrate(bps: int) -> str:
        """
        将比特/秒转换为 FFmpeg 可识别的格式

        Args:
            bps: 比特率（比特/秒）

        Returns:
            格式化后的码率字符串，如 "6M", "1500K"
        """
        if bps >= 1_000_000:
            return f"{bps / 1_000_000:.0f}M"
        elif bps >= 1_000:
            return f"{bps / 1_000:.0f}K"
        else:
            return str(bps)

    def _initialize_process(self):
        # 确定编码器
        encoder = "libx264"
        preset = "fast"

        # 如果请求使用 GPU 且环境支持
        if self.use_gpu:
            if self._check_nvenc_available():
                encoder = "h264_nvenc"
                preset = "p4"  # Medium preset for NVENC
                logger.info(f"   🚀 使用 NVENC GPU 编码: {encoder}")
            else:
                logger.warning(f"   ⚠️  未检测到 h264_nvenc，回退到 CPU 编码 (libx264)")
        else:
            logger.info(f"   🧠 使用 CPU 编码器: {encoder}")

        # 确定码率参数
        if self.target_bitrate:
            # 使用原视频码率
            bitrate_bps = self.target_bitrate
            max_bitrate_bps = int(bitrate_bps * 1.3)
            bufsize_bps = bitrate_bps * 2

            # 转换为人类可读的格式（如 6M）
            bitrate_str = self._format_bitrate(bitrate_bps)
            maxrate_str = self._format_bitrate(max_bitrate_bps)
            bufsize_str = self._format_bitrate(bufsize_bps)

            logger.info(f"   📊 使用原视频码率: {bitrate_str}bps")
        else:
            # 使用默认值
            bitrate_str = "6M"
            maxrate_str = "8M"
            bufsize_str = "12M"
            logger.info(f"   📊 使用默认码率: 6Mbps")

        # 构建 ffmpeg 命令
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",  # 减少日志输出
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            "-pix_fmt", "bgr24",
            "-r", str(self.fps),
            "-thread_queue_size", "1024",  # 增大输入队列防止阻塞
            "-i", "-",
            "-c:v", encoder,
            "-pix_fmt", "yuv420p",
            "-preset", preset,
            "-b:v", bitrate_str,
            "-maxrate", maxrate_str,
            "-bufsize", bufsize_str,
            self.filename
        ]
        
        self.process = subprocess.Popen(
            cmd, 
            stdin=subprocess.PIPE, 
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.PIPE,  # 捕获 stderr
            bufsize=0  # 无缓冲
        )

        # 🚨 关键：启动独立线程持续读取 stderr，防止缓冲区写满导致主进程死锁
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, 
            daemon=True
        )
        self._stderr_thread.start()

    def _drain_stderr(self):
        """持续消耗 stderr 输出并保留最近的日志"""
        self.stderr_logs = deque(maxlen=20)
        try:
            for line in self.process.stderr:
                # 解码并存入队列 (line 是 bytes)
                try:
                    decoded = line.decode('utf-8', errors='ignore').strip()
                    if decoded:
                        self.stderr_logs.append(decoded)
                except Exception:
                    pass
        except Exception:
            pass

    def _print_error_logs(self):
        """打印最近的错误日志"""
        if hasattr(self, 'stderr_logs') and self.stderr_logs:
            logger.error(f"\n❌ FFmpeg 错误日志 (最后 20 行):")
            for log in self.stderr_logs:
                logger.error(f"   {log}")
        else:
            logger.warning(f"\n⚠️ FFmpeg 未产生错误日志 (或被静音)")

    def _start_write_thread(self):
        """启动独立写入线程"""
        def write_worker():
            """写入线程 - 持续从队列取出数据写入 stdin"""
            while not self._stop_requested:
                try:
                    # 等待帧数据，超时 0.5 秒检查停止标志
                    frame_data = self._write_queue.get(timeout=0.5)

                    # None 是结束信号
                    if frame_data is None:
                        break

                    # 写入 FFmpeg stdin
                    try:
                        self.process.stdin.write(frame_data)
                    except (BrokenPipeError, OSError) as e:
                        with self._write_lock:
                            self._write_error = e
                        break

                except queue.Empty:
                    continue
                except Exception as e:
                    with self._write_lock:
                        self._write_error = e
                    break

        self._write_thread = threading.Thread(target=write_worker, daemon=True)
        self._write_thread.start()

    def write(self, frame):
        """
        写入一帧，队列满时持续等待并每 2 秒打印日志
        """
        if not self.isOpened():
            return False

        # 检查写入线程是否出错
        with self._write_lock:
            if self._write_error:
                logger.error(f"❌ 写入线程错误: {self._write_error}")
                self._print_error_logs()
                return False

        try:
            # 调整帧大小
            if frame.shape[0] != self.height or frame.shape[1] != self.width:
                frame = cv2.resize(frame, (self.width, self.height))

            frame_data = frame.tobytes()

            # 将帧数据放入队列
            try:
                self._write_queue.put(frame_data, block=False)
                return True
            except queue.Full:
                # 队列满，持续等待并每 2 秒打印日志
                import time
                wait_start = time.time()
                logger.info(f"⏳ 写入队列已满 ({self.WRITE_QUEUE_SIZE} 帧)，等待 FFmpeg 编码...")
                while True:
                    try:
                        self._write_queue.put(frame_data, timeout=2.0)
                        waited = time.time() - wait_start
                        logger.info(f"✅ 队列有空位，等待了 {waited:.1f} 秒")
                        return True
                    except queue.Full:
                        waited = time.time() - wait_start
                        logger.info(f"⏳ 仍在等待中... 已等待 {waited:.1f} 秒 (队列满: FFmpeg 编码速度慢于处理速度)")

        except Exception as e:
            logger.error(f"❌ 写入失败: {e}")
            self._print_error_logs()
            return False

    def isOpened(self):
        return self.process is not None and self.process.poll() is None

    def release(self):
        """关闭写入器，正确清理资源"""
        # 1. 停止写入线程
        if self._write_thread and self._write_thread.is_alive():
            self._stop_requested = True

            # 发送结束信号
            try:
                self._write_queue.put(None, timeout=1.0)
            except queue.Full:
                pass

            # 等待写入线程结束（最多等待 10 秒）
            self._write_thread.join(timeout=10)

            if self._write_thread.is_alive():
                logger.warning("⚠️  写入线程未正常结束，强制退出")

        # 2. 关闭 FFmpeg stdin
        if self.process:
            try:
                self.process.stdin.close()
            except Exception:
                pass

            # 3. 等待 FFmpeg 进程结束（编码可能需要一些时间）
            try:
                self.process.wait(timeout=30)  # 增加超时时间，给 FFmpeg 足够时间完成编码
            except subprocess.TimeoutExpired:
                logger.warning("⚠️  FFmpeg 编码超时，强制 kill")
                self.process.kill()
                self.process.wait()

            # 4. 检查退出状态
            if self.process.returncode != 0:
                logger.warning(f"⚠️  FFmpeg 异常退出 (Return Code: {self.process.returncode})")
                self._print_error_logs()

            self.process = None

        # 5. 清理队列
        while not self._write_queue.empty():
            try:
                self._write_queue.get_nowait()
            except queue.Empty:
                break


class AdClassifier(nn.Module):
    """广告品牌分类器 (二分类版本)"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def load_brand_classifier(model_dir: str, device: torch.device) -> tuple:
    """加载单个品牌的二分类器"""
    model_path = os.path.join(model_dir, "ad_classifier.pt")
    classes_path = os.path.join(model_dir, "classes-list.txt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"找不到类别列表: {classes_path}")

    with open(classes_path, "r") as f:
        classes = [line.strip() for line in f if line.strip()]

    brand_name = None
    for c in classes:
        if c.lower() != "other":
            brand_name = c
            break

    if brand_name is None:
        brand_name = os.path.basename(model_dir)

    model = AdClassifier(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model, brand_name, classes


def load_all_brand_classifiers(model_dirs: list, device: torch.device) -> dict:
    """加载所有品牌分类器"""
    classifiers = {}

    for model_dir in model_dirs:
        if not os.path.exists(model_dir):
            logger.warning(f"   ⚠️  跳过不存在的目录: {model_dir}")
            continue

        try:
            model, brand_name, classes = load_brand_classifier(model_dir, device)
            classifiers[brand_name] = (model, classes)
            logger.info(f"   ✅ {brand_name}")
        except Exception as e:
            logger.error(f"   ❌ 加载失败 {model_dir}: {e}")

    return classifiers


def calculate_iou(box1, box2):
    """计算两个框的 IoU"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    xx1 = max(x1_1, x1_2)
    yy1 = max(y1_1, y1_2)
    xx2 = min(x2_1, x2_2)
    yy2 = min(y2_1, y2_2)

    w = max(0, xx2 - xx1)
    h = max(0, yy2 - yy1)
    inter = w * h

    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)

    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


class TemporalConsistencyFixer:
    """时序一致性修复器 - 用于修复短时漏检"""

    def __init__(self, max_missing=2, iou_thresh=0.4, max_displacement=50, transform=None, device=None):
        self.max_missing = max_missing
        self.iou_thresh = iou_thresh
        self.max_displacement = max_displacement  # 最大位移限制（像素）
        self.transform = transform
        self.device = device
        self.buffer = deque()
        self.ready_buffer = deque()
        # 记录已填充的间隙，避免重复填充
        # key: (start_frame_idx, end_frame_idx, track_id)
        self.filled_gaps = set()
        # 统计补偿的检测框数量
        self.compensated_count = 0

    def add(self, frame, jersey_detections, board_detections=None, frame_idx=0):
        """
        添加帧和检测结果
        jersey_detections: list of (track_id, box, conf, ad_tensor, cls_id) - 球衣广告，需要时序补偿
        board_detections: list of (track_id, box, conf, ad_tensor, cls_id) - 场边广告，不参与补偿
        """
        if board_detections is None:
            board_detections = []
            
        frame_data = {
            "frame": frame.copy(),  # 复制帧以防止修改
            "detections": list(jersey_detections),  # 只有球衣广告参与补偿
            "board_ads": list(board_detections),  # 场边广告直接保留
            "processed": False,
            "frame_idx": frame_idx,  # 添加全局帧索引
        }
        self.buffer.append(frame_data)
        self._process()

    def _process(self):
        # 只处理最新加入的帧
        if len(self.buffer) < 2:
            # 释放安全帧
            while len(self.buffer) > self.max_missing + 1:
                self.ready_buffer.append(self.buffer.popleft())
            return

        newest_idx = len(self.buffer) - 1
        newest = self.buffer[newest_idx]

        # 尝试回溯匹配
        for gap in range(1, self.max_missing + 1):
            prev_idx = newest_idx - (gap + 1)
            if prev_idx < 0:
                continue

            prev = self.buffer[prev_idx]
            self._match_and_fill(
                prev["detections"],
                newest["detections"],
                prev_idx,
                newest_idx,
            )

        # 释放安全帧
        # 只要 buffer 长度 > max_missing + 1，最前面的帧就是安全的
        while len(self.buffer) > self.max_missing + 1:
            released = self.buffer.popleft()
            self.ready_buffer.append(released)
            # 清理过期的 filled_gaps 记录
            self._cleanup_filled_gaps(released["frame_idx"])

    def _cleanup_filled_gaps(self, released_frame_idx):
        """清理已释放帧相关的填充记录"""
        to_remove = set()
        for gap_key in self.filled_gaps:
            start_idx, end_idx, track_id = gap_key
            if start_idx <= released_frame_idx:
                to_remove.add(gap_key)
        self.filled_gaps -= to_remove

    def _match_and_fill(self, prev_dets, curr_dets, start_idx, end_idx):
        """匹配前后帧的检测框并填充中间帧"""
        # 记录已匹配的检测，避免一对多匹配
        matched_prev = set()
        matched_curr = set()
        
        for p_idx, p_det in enumerate(prev_dets):
            if p_idx in matched_prev:
                continue
                
            p_id, p_box = p_det[0], p_det[1]
            best_match_idx = None
            best_match_score = -1
            
            for c_idx, c_det in enumerate(curr_dets):
                if c_idx in matched_curr:
                    continue
                    
                c_id, c_box = c_det[0], c_det[1]

                # 计算中心点位移
                p_cx, p_cy = (p_box[0] + p_box[2]) / 2, (p_box[1] + p_box[3]) / 2
                c_cx, c_cy = (c_box[0] + c_box[2]) / 2, (c_box[1] + c_box[3]) / 2
                displacement = ((p_cx - c_cx) ** 2 + (p_cy - c_cy) ** 2) ** 0.5

                # 位移过大，跳过（无论 ID 是否匹配）
                if self.max_displacement > 0 and displacement > self.max_displacement:
                    continue

                # 计算 IoU
                iou = calculate_iou(p_box, c_box)

                # IoU 必须满足阈值
                if iou < self.iou_thresh:
                    continue
                
                # 综合评分：IoU 越高越好，位移越小越好
                # 归一化位移分数 (0-1，越小越好)
                disp_score = 1.0 - (displacement / self.max_displacement) if self.max_displacement > 0 else 1.0
                # 综合分数 = IoU * 0.6 + 位移分数 * 0.4
                combined_score = iou * 0.6 + disp_score * 0.4
                
                # ID 匹配有额外加分
                if (p_id == c_id) and (p_id != -1) and (p_id >= 0):
                    combined_score += 0.5  # ID 匹配加分

                if combined_score > best_match_score:
                    best_match_idx = c_idx
                    best_match_score = combined_score

            # 如果找到匹配，填充中间帧
            if best_match_idx is not None:
                c_det = curr_dets[best_match_idx]
                
                # 检查是否已经填充过这个间隙
                gap_key = (start_idx, end_idx, p_id)
                if gap_key not in self.filled_gaps:
                    self._fill_intermediates(p_det, c_det, start_idx, end_idx)
                    self.filled_gaps.add(gap_key)

                matched_prev.add(p_idx)
                matched_curr.add(best_match_idx)

    def _fill_intermediates(self, start_det, end_det, start_idx_in_buffer, end_idx_in_buffer):
        """填充中间帧的检测框"""
        steps = end_idx_in_buffer - start_idx_in_buffer
        if steps <= 1:
            return  # 没有中间帧需要填充
            
        s_box = start_det[1]
        e_box = end_det[1]
        track_id = start_det[0]  # 使用之前的 ID

        for i in range(1, steps):
            buf_idx = start_idx_in_buffer + i
            frame_data = self.buffer[buf_idx]

            ratio = i / steps
            interp_box = self._interpolate_box(s_box, e_box, ratio)

            # 检查是否已有相同 track_id 的检测（避免重复）
            has_same_track = False

            # 计算补帧框的中心点
            ix1, iy1, ix2, iy2 = interp_box
            icx, icy = (ix1 + ix2) / 2, (iy1 + iy2) / 2

            for d_i, existing in enumerate(frame_data['detections']):
                ex_box = existing[1]

                # 计算 IoU
                iou = calculate_iou(interp_box, ex_box)

                # 计算中心点距离
                ex1, ey1, ex2, ey2 = map(float, ex_box)
                ecx, ecy = (ex1 + ex2) / 2, (ey1 + ey2) / 2
                dist = ((icx - ecx) ** 2 + (icy - ecy) ** 2) ** 0.5

                # 判定重复的标准 (不再依赖 ID):
                # 1. IoU 较高 (> 0.6) - 说明位置基本重合
                # 2. 或者中心点非常接近 (< 30px) 且有一定重叠 (> 0.3) - 防止小框重叠度计算偏低
                is_duplicate = False

                if iou > 0.6:
                    is_duplicate = True
                elif dist < 30 and iou > 0.3:
                    is_duplicate = True

                if is_duplicate:
                    has_same_track = True
                    break

            if not has_same_track:
                # 生成补间检测
                x1, y1, x2, y2 = map(int, interp_box)
                h, w = frame_data["frame"].shape[:2]
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w, x2); y2 = min(h, y2)

                if (x2 - x1) < 5 or (y2 - y1) < 5:
                    continue

                # 裁剪图像并转 tensor
                ad_patch = frame_data["frame"][y1:y2, x1:x2]
                if ad_patch.size == 0:
                    continue

                if self.transform is not None:
                    ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                    ad_tensor = self.transform(Image.fromarray(ad_pil))
                    if self.device:
                        ad_tensor = ad_tensor.to(self.device)
                else:
                    ad_tensor = None

                # 构造检测结果: (track_id, box, conf, tensor, cls_id, is_compensated)
                # 保留 start_det 的额外信息 (如 class_id)
                cls_id = start_det[4] if len(start_det) > 4 else -1
                new_det = (track_id, (x1, y1, x2, y2), 0.5, ad_tensor, cls_id, True)  # 最后一个 True 表示是补偿的
                self.compensated_count += 1
                frame_data["detections"].append(new_det)

    def _interpolate_box(self, b1, b2, ratio):
        return tuple(b1[i] + (b2[i] - b1[i]) * ratio for i in range(4))

    def get_ready(self):
        res = []
        while self.ready_buffer:
            res.append(self.ready_buffer.popleft())
        return res

    def finish(self):
        while self.buffer:
            self.ready_buffer.append(self.buffer.popleft())


class VoteBuffer:
    """多帧投票缓冲区 - 用于时序平滑"""

    def __init__(self, window_size: int = 5, brands: list = None):
        """
        Args:
            window_size: 投票窗口大小 (帧数)
            brands: 品牌列表 (当前未使用，保留以兼容)
        """
        self.window_size = window_size
        self.buffers = {}

    def add(self, track_id: int, brand: str, confidence: float):
        """添加单帧分类结果"""
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.window_size)
        self.buffers[track_id].append((brand, confidence))

    def get_voted_result(self, track_id: int, threshold: float = 0.3) -> tuple:
        """
        获取投票后的结果

        Args:
            track_id: 跟踪ID
            threshold: 投票稳定性阈值，低于此值返回 "other"

        Returns:
            (brand, confidence, stability)
            stability: 0-1 之间，表示投票一致性
        """
        if track_id not in self.buffers or len(self.buffers[track_id]) == 0:
            return "other", 0.0, 0.0

        buffer = self.buffers[track_id]

        # 统计每个品牌的出现次数和置信度
        brand_votes = defaultdict(lambda: {"count": 0, "conf_sum": 0.0})
        for brand, conf in buffer:
            brand_votes[brand]["count"] += 1
            brand_votes[brand]["conf_sum"] += conf

        # 找出得票最多的品牌
        best_brand = "other"
        best_score = -1
        best_stability = 0.0
        best_conf = 0.0

        for brand, stats in brand_votes.items():
            count = stats["count"]
            avg_conf = stats["conf_sum"] / count
            stability = count / len(buffer)
            score = stability * 0.6 + avg_conf * 0.4

            if score > best_score:
                best_score = score
                best_brand = brand
                best_stability = stability
                best_conf = avg_conf

        # 如果稳定性低于阈值，返回 other
        if best_stability < threshold:
            return "other", 0.0, best_stability

        return best_brand, best_conf, best_stability

    def remove(self, track_id: int):
        """移除跟踪ID"""
        if track_id in self.buffers:
            del self.buffers[track_id]


def classify_with_binary_classifiers_enhanced(
    ad_tensor: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
    use_multi_scale: bool = False,
) -> tuple:
    """
    使用多个二分类器判断广告品牌 (单张量版本，当前未使用)

    注意: 此函数未被主流程调用，实际使用的是批量版本 classify_batch_with_binary_classifiers

    Args:
        ad_tensor: 预处理后的图像张量 (1, C, H, W)
        classifiers: {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        cls_threshold: 分类置信度阈值
        use_multi_scale: 是否使用多尺度采样 (未完全实现)

    Returns:
        tuple: (detected_brand, confidence, all_scores)
    """
    best_brand = "other"
    best_conf = 0.0
    all_scores = {}  # {brand: confidence}

    # 只检查需要打码的品牌
    for brand in mask_brands:
        if brand not in classifiers:
            continue

        model, classes = classifiers[brand]

        # 获取品牌索引
        brand_idx = 1
        for i, c in enumerate(classes):
            if c.lower() != "other":
                brand_idx = i
                break

        with torch.no_grad():
            if use_multi_scale:
                # 多尺度采样: 原始 + 缩放
                scores = []
                scales = [1.0, 0.9, 1.1]

                for scale in scales:
                    if scale == 1.0:
                        scaled_tensor = ad_tensor
                    else:
                        # 对 PIL 图像进行缩放 (需要在调用前处理)
                        # 这里简化处理，直接使用原始
                        scaled_tensor = ad_tensor

                    outputs = model(scaled_tensor)
                    probs = torch.softmax(outputs, dim=1)
                    brand_prob = probs[0, brand_idx].item()
                    scores.append(brand_prob)

                # 取平均
                brand_prob = np.mean(scores)
            else:
                outputs = model(ad_tensor)
                probs = torch.softmax(outputs, dim=1)
                brand_prob = probs[0, brand_idx].item()

            all_scores[brand] = brand_prob

            if brand_prob > best_conf:
                best_conf = brand_prob
                if brand_prob > cls_threshold:
                    best_brand = brand

    return best_brand, best_conf, all_scores


def classify_batch_with_binary_classifiers(
    ad_tensors: torch.Tensor,
    classifiers: dict,
    mask_brands: list,
    cls_threshold: float = 0.9,
) -> list:
    """
    批量使用二分类器判断广告品牌 (主流程使用的函数)

    Args:
        ad_tensors: 批量预处理后的图像张量 (N, C, H, W)
        classifiers: 品牌分类器字典 {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        cls_threshold: 分类置信度阈值

    Returns:
        list: [(brand, confidence), ...] 每个张量的分类结果
    """
    if ad_tensors.size(0) == 0:
        return []

    batch_size = ad_tensors.size(0)
    best_brands = ["other"] * batch_size
    best_confs = [0.0] * batch_size

    for brand in mask_brands:
        if brand not in classifiers:
            continue

        model, classes = classifiers[brand]

        brand_idx = 1
        for i, c in enumerate(classes):
            if c.lower() != "other":
                brand_idx = i
                break

        with torch.no_grad():
            outputs = model(ad_tensors)
            probs = torch.softmax(outputs, dim=1)
            brand_probs = probs[:, brand_idx].cpu().numpy()

            for i, prob in enumerate(brand_probs):
                if prob > best_confs[i]:
                    best_confs[i] = prob
                    if prob > cls_threshold:
                        best_brands[i] = brand

    return list(zip(best_brands, best_confs))


def apply_blur(frame, mask, blur_strength=51):
    """对指定区域应用高斯模糊"""
    if blur_strength % 2 == 0:
        blur_strength += 1

    blurred = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    mask = mask.astype(np.float32) / 255.0
    mask = np.expand_dims(mask, axis=2)

    result = frame * (1 - mask) + blurred * mask
    return result.astype(np.uint8)


def process_video(
    video_path,
    output_path,
    seg_model,
    classifiers,
    mask_brands,
    device,
    transform,
    conf_threshold=0.1,
    blur_strength_config=None,
    debug=False,
    cls_threshold=0.9,
    use_track=True,
    vote_window=0,
    adaptive_threshold=False,
    yolo_only=False,
    max_missing_frames=2,
    iou_threshold=0.4,
    max_displacement=50,
    progress_callback=None,
):
    """
    处理单个视频 (增强版)

    Args:
        video_path: 输入视频路径
        output_path: 输出目录
        seg_model: YOLO 分割模型
        classifiers: 品牌分类器字典 {brand_name: (model, classes)}
        mask_brands: 需要打码的品牌列表
        device: 计算设备 (cpu/cuda/mps)
        transform: 图像预处理变换
        conf_threshold: YOLO 检测置信度阈值 (默认: 0.1)
        blur_strength_config: 模糊强度配置 {brand: strength}
        debug: 是否在输出视频上绘制检测框和分类信息
        cls_threshold: CNN 分类置信度阈值 (默认: 0.9)
        use_track: 是否启用 YOLO 目标跟踪
        vote_window: 多帧投票窗口大小，0 表示禁用
        adaptive_threshold: 自适应阈值 (当前未实现，保留以兼容)
        yolo_only: 只使用 YOLO 检测，跳过 CNN 分类
        max_missing_frames: 时序补偿允许的最大缺失帧数
        iou_threshold: 时序补偿的 IoU 阈值
        max_displacement: 时序补偿的最大位移限制 (像素)

    Returns:
        bool: 处理是否成功
    """
    if blur_strength_config is None:
        blur_strength_config = {"default": 51}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"❌ 无法打开视频: {video_path}")
        return False

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 获取原视频格式
    video_path_obj = Path(video_path)
    video_name = video_path_obj.stem
    original_ext = video_path_obj.suffix  # 原扩展名，如 .avi, .mp4

    # 输出原视频基础信息
    logger.info(f"\n{'='*50}")
    logger.info(f"📼 原视频信息: {video_path}")
    logger.info(f"{'='*50}")
    logger.info(f"📐 分辨率: {width}x{height}")
    logger.info(f"🎞️  帧率: {fps} FPS")
    logger.info(f"🎬 总帧数: {total_frames}")
    logger.info(f"📦 容器格式: {original_ext}")
    duration = total_frames / fps if fps > 0 else 0
    logger.info(f"⏱️  时长: {duration:.2f} 秒 ({duration/60:.1f} 分钟)")

    # 读取原视频码率
    original_bitrate, _, _, _ = get_video_bitrate(video_path)
    if original_bitrate > 0:
        bitrate_mbps = original_bitrate / 1_000_000
        logger.info(f"📊 原视频码率: {bitrate_mbps:.2f} Mbps")
    logger.info(f"{'='*50}\n")

    suffix = "_masked_debug" if debug else "_masked"
    output_file = os.path.join(output_path, f"{video_name}{suffix}{original_ext}")

    # 使用自定义 FFmpegVideoWriter 替代 OpenCV VideoWriter
    # 检查是否应该尝试使用 GPU (如果有 CUDA 设备)
    use_gpu_encode = False
    if isinstance(device, str) and "cuda" in device:
        use_gpu_encode = True
    elif isinstance(device, torch.device) and device.type == "cuda":
        use_gpu_encode = True

    try:
        # 传递原视频码率给 FFmpegVideoWriter
        out = FFmpegVideoWriter(
            output_file,
            width,
            height,
            fps,
            use_gpu=use_gpu_encode,
            target_bitrate=original_bitrate if original_bitrate > 0 else None
        )
    except Exception as e:
        logger.error(f"❌ 无法初始化视频写入器: {e}")
        cap.release()
        return False

    if not out.isOpened():
        logger.error(f"❌ 视频写入器未正常启动")
        cap.release()
        return False

    stats = {
        "masked_count": 0,
        "total_ads": 0,
        "classify_count": 0,
    }

    track_cache = {} if use_track else None
    vote_buffer = (
        VoteBuffer(window_size=vote_window, brands=mask_brands)
        if vote_window > 0
        else None
    )

    # 初始化时序修复器
    consistency_fixer = TemporalConsistencyFixer(
        max_missing=max_missing_frames,
        iou_thresh=iou_threshold,
        max_displacement=max_displacement,
        transform=transform,
        device=device,
    )

    pbar = tqdm(total=total_frames, desc=f"处理 {video_name}", unit="帧")

    def process_and_write_frame(frame_data):
        frame = frame_data["frame"]
        jersey_detections = frame_data["detections"]  # 球衣广告（可能包含补偿的）
        board_detections = frame_data.get("board_ads", [])  # 场边广告（原始检测）
        
        # 合并所有检测
        all_detections = list(board_detections) + list(jersey_detections)
        
        ad_tensors_list = []
        valid_indices = []
        brand_masks = {}
        debug_annotations = []
        
        # 1. 收集 detection 并处理无需分类的 (YOLO Only / Board Ad)
        # detections items: (track_id, box, conf, ad_tensor, cls_id, is_compensated)
        for i, det in enumerate(all_detections):
            track_id, box, conf, ad_tensor = det[:4]
            cls_id = det[4] if len(det) > 4 else -1
            is_compensated = det[5] if len(det) > 5 else False
            x1, y1, x2, y2 = map(int, box)
            
            stats["total_ads"] += 1

            if yolo_only:
                stats["masked_count"] += 1
                if debug:
                    debug_annotations.append({
                        "box": box, "seg_conf": conf, "brand": "YOLO",
                        "cls_conf": 1.0, "stability": 0.0, "is_compensated": is_compensated
                    })
                if "yolo" not in brand_masks:
                    brand_masks["yolo"] = np.zeros((height, width), dtype=np.uint8)
                cv2.rectangle(brand_masks["yolo"], (x1, y1), (x2, y2), 255, -1)
                continue
            
            if cls_id == 0:  # Board Ad
                stats["masked_count"] += 1
                if debug:
                    debug_annotations.append({
                        "box": box, "seg_conf": conf, "brand": "BOARD_AD",
                        "cls_conf": 1.0, "stability": 0.0, "is_compensated": is_compensated
                    })
                if "board_ad" not in brand_masks:
                    brand_masks["board_ad"] = np.zeros((height, width), dtype=np.uint8)
                cv2.rectangle(brand_masks["board_ad"], (x1, y1), (x2, y2), 255, -1)
                continue
            
            if ad_tensor is not None:
                ad_tensors_list.append(ad_tensor)
                valid_indices.append(i)
            elif debug:
                # 如果没有 tensor (可能是框太小)，在 debug 模式下也显示出来
                debug_annotations.append({
                    "box": box, "seg_conf": conf, "brand": "Invalid",
                    "cls_conf": 0.0, "stability": 0.0, 
                    "is_compensated": is_compensated
                })

        # 2. 批量分类
        if ad_tensors_list:
            # 确保所有张量都在同一设备上
            ad_tensors_list = [t.to(device) for t in ad_tensors_list]
            ad_tensors = torch.stack(ad_tensors_list)
            classifications = classify_batch_with_binary_classifiers(
                ad_tensors, classifiers, mask_brands, cls_threshold
            )
            stats["classify_count"] += len(ad_tensors_list)

            for idx_in_list, (brand, cls_conf_val) in enumerate(classifications):
                orig_idx = valid_indices[idx_in_list]
                det = all_detections[orig_idx]
                track_id, box, conf = det[:3]
                is_compensated = det[5] if len(det) > 5 else False
                x1, y1, x2, y2 = map(int, box)

                stability = 0.0
                if vote_buffer:
                    vote_buffer.add(track_id, brand, cls_conf_val)
                    voted_brand, voted_conf, stability = vote_buffer.get_voted_result(
                        track_id
                    )
                    if voted_brand != "other":
                        brand, cls_conf_val = voted_brand, voted_conf

                if debug:
                    debug_annotations.append({
                        "box": box, "seg_conf": conf, "brand": brand,
                        "cls_conf": cls_conf_val, "stability": stability,
                        "is_compensated": is_compensated
                    })

                if brand.lower() in [b.lower() for b in mask_brands]:
                    stats["masked_count"] += 1
                    if brand not in brand_masks:
                        brand_masks[brand] = np.zeros((height, width), dtype=np.uint8)
                    cv2.rectangle(brand_masks[brand], (x1, y1), (x2, y2), 255, -1)

        # 3. 模糊处理
        default_blur = blur_strength_config.get("default", 51)
        for brand, mask in brand_masks.items():
            if np.any(mask):
                blur_strength = blur_strength_config.get(brand, default_blur)
                frame = apply_blur(frame, mask, blur_strength)

        # 4. Debug 绘制 / 写入
        if debug:
            frame_number = int(pbar.n)
            cv2.putText(
                frame, f"Frame: {frame_number}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
            )
            for ann in debug_annotations:
                ax1, ay1, ax2, ay2 = map(int, ann["box"])
                is_comp = ann.get("is_compensated", False)
                
                # 补偿的框用橙色，普通框用绿色
                box_color = (0, 165, 255) if is_comp else (0, 255, 0)  # BGR: 橙色 vs 绿色
                box_thickness = 3 if is_comp else 2
                
                cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), box_color, box_thickness)
                
                # 添加 COMP 标记
                if is_comp:
                    cv2.putText(frame, "COMP", (ax1, ay1 - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                
                seg_label = f"SEG: {ann['seg_conf']:.2f}"
                cv2.putText(frame, seg_label, (ax1, ay1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
                stability = ann.get("stability", 0.0)
                cls_label = f"{ann['brand']} ({ann['cls_conf']:.2f}) STB:{stability:.2f}"
                cv2.putText(frame, cls_label, (ax1, ay2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        out.write(frame)
        pbar.update(1)

    # 主循环
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if use_track:
            results = seg_model.track(
                frame, conf=conf_threshold, persist=True, verbose=False, save=False
            )
        else:
            results = seg_model(frame, conf=conf_threshold, verbose=False, save=False)

        current_detections = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = (
                result.boxes.cls.cpu().numpy()
                if result.boxes.cls is not None
                else []
            )
            track_ids = (
                result.boxes.id.cpu().numpy().astype(int)
                if result.boxes.id is not None
                else None
            )

            for i, box in enumerate(boxes):
                track_id = track_ids[i] if track_ids is not None else i
                conf = confs[i]
                cls_id = int(classes[i]) if len(classes) > i else -1
                
                x1, y1, x2, y2 = map(int, box)
                
                ad_tensor = None
                # Create tensor if needed
                if not yolo_only and cls_id != 0:
                    ad_patch = frame[y1:y2, x1:x2]
                    if ad_patch.size > 0:
                        ad_pil = cv2.cvtColor(ad_patch, cv2.COLOR_BGR2RGB)
                        ad_tensor = transform(Image.fromarray(ad_pil))
                
                current_detections.append((track_id, box, conf, ad_tensor, cls_id))

        # 分离 board ads 和 jersey ads
        # board ads 不参与时序补偿，直接添加到当前帧
        # jersey ads 通过 consistency_fixer 进行时序补偿
        board_ads = [det for det in current_detections if det[4] == 0]  # cls_id == 0
        jersey_ads = [det for det in current_detections if det[4] != 0]  # cls_id != 0
        
        # 只对球衣广告进行时序补偿，board ads 直接保留
        consistency_fixer.add(frame, jersey_ads, board_ads, frame_idx=frame_idx)
        
        ready_frames = consistency_fixer.get_ready()
        for frame_data in ready_frames:
            process_and_write_frame(frame_data)

        frame_idx += 1

        # 更新进度回调（基于实际处理的帧数）
        if progress_callback:  # 每帧都更新
            progress_percent = int((frame_idx / total_frames) * 100)
            progress_callback(progress_percent)

    # Flush
    consistency_fixer.finish()
    ready_frames = consistency_fixer.get_ready()
    for frame_data in ready_frames:
        process_and_write_frame(frame_data)

    pbar.close()
    cap.release()
    out.release()

    # 合并音频（ffmpeg 操作）
    merge_success = merge_audio_ffmpeg(output_file, video_path, output_file)

    # 确保最终进度为 100%
    if progress_callback:
        progress_callback(100)

    cache_hit_rate = (
        ((stats["total_ads"] - stats["classify_count"]) / stats["total_ads"] * 100)
        if stats["total_ads"] > 0
        else 0
    )
    logger.info(f"✅ {video_name}: 检测 {stats['total_ads']} 个广告, 打码 {stats['masked_count']} 个目标品牌")
    if vote_buffer:
        logger.info(f"   🗳️  投票窗口: {vote_window} 帧")
    # 分类优化：跳过 Board Ad 的分类，减少 CNN 推理次数
    skipped_count = stats["total_ads"] - stats["classify_count"]
    logger.info(f"   📊 分类统计: CNN 分类 {stats['classify_count']} 次, 跳过 {skipped_count} 次 ({cache_hit_rate:.1f}%)")
    logger.info(f"   ⏱️  时序补偿: Max Gap {max_missing_frames}, IoU {iou_threshold}")
    if consistency_fixer.compensated_count > 0:
        logger.info(f"   🔧 补偿检测: {consistency_fixer.compensated_count} 个框被时序补偿修复")
    logger.info(f"   输出: {output_file}")

    # 检查最终文件是否存在
    if not os.path.exists(output_file):
        logger.error(f"❌ 输出文件不存在: {output_file}")
        return False

    return True


def main():
    # 配置日志（使用上海时区）
    setup_logging()

    config = load_default_config()
    default_seg_model = config.get("models", {}).get("segment_model_path")
    default_cls_models = config.get("models", {}).get("brands_classify_model_path", [])
    default_brands = config.get("brands", [])
    blur_strength_config = config.get("blur-strength", {"default": 51})

    parser = argparse.ArgumentParser(description="视频广告打码工具 (增强版)")
    parser.add_argument(
        "--videos", nargs="+", required=True, help="需要处理的视频文件列表"
    )
    parser.add_argument(
        "--output-path", default="./output", help="输出目录 (默认: ./output)"
    )
    parser.add_argument(
        "--ad-seg-model-path", default=default_seg_model, help="YOLO 广告分割模型路径"
    )
    parser.add_argument(
        "--ad-cls-model-paths",
        nargs="+",
        default=default_cls_models,
        help="二分类器目录列表",
    )
    parser.add_argument(
        "--mask-brands", nargs="+", default=default_brands, help="需要打码的品牌列表"
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.05,
        help="YOLO 检测置信度阈值 (默认: 0.1)",
    )
    parser.add_argument(
        "--cls-threshold",
        type=float,
        default=0.3,
        help="CNN 分类置信度阈值 (默认: 0.85，降低以提高召回率)",
    )
    parser.add_argument("--blur-strength", type=int, default=51, help="模糊强度")
    parser.add_argument("--debug", action="store_true", help="调试模式")
    parser.add_argument("--no-track", action="store_true", help="禁用 YOLO 跟踪")
    parser.add_argument(
        "--yolo-only",
        action="store_true",
        help="只进行 YOLO 检测，跳过 CNN 分类（用于对比测试）",
    )

    # 新增参数
    parser.add_argument(
        "--vote-window",
        type=int,
        default=11,
        help="多帧投票窗口大小 (默认: 5，0 表示禁用)",
    )
    parser.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="启用自适应阈值 (根据投票稳定性动态调整)",
    )
    parser.add_argument(
        "--max-missing-frames",
        type=int,
        default=1,
        help="允许目标连续缺失的最大帧数 (默认: 2)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="时序补偿的 IoU 阈值 (默认: 0.8)",
    )
    parser.add_argument(
        "--max-displacement",
        type=float,
        default=50,
        help="时序补偿的最大位移限制(像素), 0表示不限制 (默认: 30)",
    )

    args = parser.parse_args()

    if not args.ad_seg_model_path:
        logger.error("❌ 未指定 YOLO 分割模型路径")
        return

    # yolo_only 模式下，分类器和品牌不是必需的
    if not args.yolo_only:
        if not args.ad_cls_model_paths:
            logger.error("❌ 未指定 CNN 分类器目录")
            return
        if not args.mask_brands:
            logger.error("❌ 未指定需要打码的品牌")
            return

    # 设备配置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    logger.info("=" * 60)
    logger.info("🎬 视频广告打码工具 (增强版)")
    logger.info("=" * 60)
    logger.info(f"📹 视频数量: {len(args.videos)}")
    if args.yolo_only:
        logger.info(f"🔍 模式: YOLO 只检模式 (跳过 CNN 分类)")
    else:
        logger.info(f"🎯 目标品牌: {', '.join(args.mask_brands)}")
        logger.info(f"🤖 分类器数量: {len(args.ad_cls_model_paths)}")
    logger.info(f"📂 输出目录: {args.output_path}")
    logger.info(f"🖥️  设备: {device}")
    logger.info(f"📊 YOLO 阈值: {args.conf_threshold}")
    if args.no_track:
        logger.info(f"ℹ️  跟踪模式: 禁用 (--no-track)")
    if not args.yolo_only:
        logger.info(
            f"🗳️  投票窗口: {args.vote_window} 帧"
            if args.vote_window > 0
            else "🗳️  投票: 禁用"
        )
        logger.info(f"📊 分类阈值: {args.cls_threshold}")
        if args.adaptive_threshold:
            logger.info(f"🔄 自适应阈值: 启用")
    logger.info("=" * 60)

    os.makedirs(args.output_path, exist_ok=True)

    # 加载 YOLO 模型
    logger.info("\n📦 加载 YOLO 分割模型...")
    if not os.path.exists(args.ad_seg_model_path):
        logger.error(f"❌ 模型不存在: {args.ad_seg_model_path}")
        return
    seg_model = YOLO(args.ad_seg_model_path)
    logger.info("✅ YOLO 模型加载成功")

    # yolo_only 模式：跳过分类器加载
    if args.yolo_only:
        classifiers = {}
        valid_brands = []
        transform = None
    else:
        # 加载分类器
        logger.info("\n📦 加载品牌二分类器...")
        needed_paths = []
        for path in args.ad_cls_model_paths:
            brand_name = os.path.basename(path)
            if brand_name.lower() in [b.lower() for b in args.mask_brands]:
                needed_paths.append(path)

        if not needed_paths:
            logger.error(f"❌ 没有找到目标品牌的分类器!")
            return

        logger.info(f"   📋 需要加载: {[os.path.basename(p) for p in needed_paths]}")
        classifiers = load_all_brand_classifiers(needed_paths, device)

        if not classifiers:
            logger.error("❌ 没有成功加载任何分类器!")
            return

        logger.info(f"✅ 成功加载 {len(classifiers)} 个分类器")

        valid_brands = [b for b in args.mask_brands if b in classifiers]
        if not valid_brands:
            logger.error("❌ 没有有效的目标品牌!")
            return

        logger.info(f"\n🎯 有效目标品牌: {valid_brands}")

        # 数据预处理
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    # 处理视频
    logger.info("\n" + "=" * 60)
    for video in args.videos:
        if not os.path.exists(video):
            logger.error(f"❌ 视频不存在: {video}")
            continue

        process_video(
            video,
            args.output_path,
            seg_model,
            classifiers,
            valid_brands,
            device,
            transform,
            args.conf_threshold,
            blur_strength_config,
            args.debug,
            args.cls_threshold,
            not args.no_track,
            args.vote_window,
            args.adaptive_threshold,
            args.yolo_only,
            args.max_missing_frames,
            args.iou_threshold,
            args.max_displacement,
        )

    logger.info("\n✅ 全部处理完成!")


if __name__ == "__main__":
    main()
