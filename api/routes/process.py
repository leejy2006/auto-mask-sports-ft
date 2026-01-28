"""处理接口"""
import os
import queue
import threading
import logging
from typing import List
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from api.models.schemas import ProcessRequest, ProcessResponse, TaskResult
from api.services.task_manager import task_manager, TaskManager
from api.services.video_processor import get_processor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/process", tags=["处理"])


class TaskQueue:
    """任务队列（串行处理）"""

    def __init__(self, max_size: int = 100):
        self._queue: queue.Queue[str] = queue.Queue(maxsize=max_size)
        self._processing: str = None
        self._queued: set[str] = set()  # 记录已在队列中的任务
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread = None
        self._stop_event = threading.Event()
        self._start_worker()

    def _start_worker(self):
        """启动工作线程"""
        def worker():
            logger.info("工作线程启动")
            while not self._stop_event.is_set():
                try:
                    file_path = self._queue.get(timeout=1)
                    logger.info(f"从队列获取任务: {file_path}")

                    with self._lock:
                        self._processing = file_path
                        self._queued.discard(file_path)  # 从队列记录中移除

                    # 获取任务状态
                    status = task_manager.get(file_path)
                    if status and status.status == "pending":
                        logger.info(f"开始处理任务: {file_path}")
                        self._process_task(status)
                    else:
                        logger.warning(f"任务状态不是 pending: {file_path}, status={status.status if status else None}")

                    with self._lock:
                        self._processing = None

                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Worker error: {e}", exc_info=True)
                    with self._lock:
                        self._processing = None

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    def _process_task(self, status):
        """处理单个任务"""
        logger.info(f"开始处理任务: {status.input_path}")

        try:
            # 更新为处理中
            task_manager.update(
                status.input_path,
                status="processing",
                percent=0
            )
            logger.info(f"任务状态已更新为 processing: {status.input_path}")

            # 获取处理器
            processor = get_processor()

            # 创建进度回调函数
            def progress_callback(percent: int):
                """进度回调函数"""
                task_manager.update(
                    status.input_path,
                    percent=percent
                )

            # 处理视频（带进度回调）
            success, output_path, error = processor.process(
                input_path=status.input_path,
                force=False,
                progress_callback=progress_callback
            )

            if success:
                task_manager.update(
                    status.input_path,
                    status="completed",
                    output_path=output_path,
                    percent=100
                )
                logger.info(f"任务完成: {status.input_path}")
            else:
                task_manager.update(
                    status.input_path,
                    status="failed",
                    reason=error
                )
                logger.error(f"任务失败: {status.input_path}, reason={error}")

        except Exception as e:
            logger.error(f"处理任务异常: {status.input_path}, error={e}", exc_info=True)
            task_manager.update(
                status.input_path,
                status="failed",
                reason=f"处理异常: {str(e)}"
            )

    def add(self, file_path: str) -> bool:
        """添加任务到队列"""
        with self._lock:
            # 检查是否已经在队列中或正在处理
            if file_path in self._queued or self._processing == file_path:
                return True  # 已在队列中，视为成功

        try:
            self._queue.put(file_path, block=False)
            with self._lock:
                self._queued.add(file_path)
            return True
        except queue.Full:
            return False

    def is_processing(self, file_path: str) -> bool:
        """检查是否正在处理"""
        with self._lock:
            return self._processing == file_path

    def is_queued(self, file_path: str) -> bool:
        """检查是否在队列中"""
        with self._lock:
            return file_path in self._queued


# 全局队列
_task_queue: TaskQueue = None


def get_queue() -> TaskQueue:
    """获取任务队列"""
    global _task_queue
    if _task_queue is None:
        max_size = int(os.environ.get("QUEUE_SIZE", "100"))
        _task_queue = TaskQueue(max_size=max_size)
    return _task_queue


@router.post("", response_model=ProcessResponse)
def process_videos(request: ProcessRequest):
    """处理视频"""
    if not request.inputs:
        raise HTTPException(status_code=400, detail="inputs 不能为空")

    task_queue = get_queue()
    results = []

    for video_path in request.inputs:
        # 检查文件是否存在
        if not os.path.exists(video_path):
            results.append(TaskResult(
                input=video_path,
                output=None,
                percent=0,
                reason="文件不存在"
            ))
            continue

        # 获取或创建任务
        status = task_manager.get(video_path)
        if status is None:
            status = task_manager.create(video_path)
            logger.info(f"创建新任务: {video_path}")

        # 如果任务已完成或失败，且输出文件存在，直接返回结果
        if status.status in ("completed", "failed"):
            processor = get_processor()
            output_path = processor.get_output_path(video_path)
            if os.path.exists(output_path):
                results.append(TaskResult(
                    input=video_path,
                    output=output_path,
                    percent=100 if status.status == "completed" else 0,
                    reason=None
                ))
                continue
            else:
                # 文件不存在，重新创建任务
                status = task_manager.create(video_path)
                logger.info(f"重新创建任务（文件不存在）: {video_path}")

        # 如果任务正在处理，返回当前状态
        if status and status.status == "processing":
            logger.info(f"任务正在处理中: {video_path}")
            results.append(TaskResult(
                input=video_path,
                output=status.output_path,
                percent=status.percent,
                reason=None
            ))
            continue

        # 添加到队列（pending 状态或新创建的任务）
        if not task_queue.add(video_path):
            logger.error(f"队列已满: {video_path}")
            results.append(TaskResult(
                input=video_path,
                output=None,
                percent=0,
                reason="队列已满"
            ))
            continue

        logger.info(f"任务已添加到队列: {video_path}")
        results.append(TaskResult(
            input=video_path,
            output=None,
            percent=0,
            reason=None
        ))

    # 判断整体状态
    all_success = all(r.reason is None for r in results)
    all_completed = all(r.percent == 100 for r in results if r.reason is None)

    # 检查是否有文件不存在
    has_not_found = any(r.reason == "文件不存在" for r in results)

    if has_not_found:
        return ProcessResponse(status=404, content="文件不存在", data=results)
    elif all_success and all_completed:
        return ProcessResponse(status=200, content="处理完成", data=results)
    elif all_success:
        return ProcessResponse(status=200, content="处理中", data=results)
    else:
        return ProcessResponse(status=206, content="部分完成", data=results)
