"""任务状态管理（文件缓存）"""
import os
import json
import hashlib
import time
import logging
from pathlib import Path
from typing import Optional
from threading import Lock

from api.models.schemas import TaskStatus

logger = logging.getLogger(__name__)


class TaskManager:
    """任务状态管理器"""

    def __init__(self):
        self._lock = Lock()
        self._cache: dict[str, TaskStatus] = {}  # 内存缓存

    @staticmethod
    def get_task_id(file_path: str) -> str:
        """生成任务ID（文件路径的MD5）"""
        return hashlib.md5(file_path.encode()).hexdigest()

    def _get_state_dir(self, file_path: str) -> Path:
        """获取状态文件所在目录"""
        video_dir = Path(file_path).parent
        state_dir = video_dir / ".task_states"
        return state_dir

    def _get_state_file(self, task_id: str, file_path: str) -> Path:
        """获取状态文件路径"""
        state_dir = self._get_state_dir(file_path)
        return state_dir / f"{task_id}.json"

    def get(self, file_path: str) -> Optional[TaskStatus]:
        """获取任务状态"""
        task_id = self.get_task_id(file_path)

        with self._lock:
            # 先查内存缓存
            if task_id in self._cache:
                return self._cache[task_id]

            # 再查文件
            state_file = self._get_state_file(task_id, file_path)
            if state_file.exists():
                with open(state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                status = TaskStatus(**data)
                self._cache[task_id] = status
                return status

        return None

    def create(self, file_path: str) -> TaskStatus:
        """创建新任务"""
        task_id = self.get_task_id(file_path)
        now = int(time.time())

        status = TaskStatus(
            task_id=task_id,
            status="pending",
            input_path=file_path,
            percent=0,
            created_at=now,
            updated_at=now
        )

        self._save(status)
        return status

    def update(self, file_path: str, **kwargs) -> Optional[TaskStatus]:
        """更新任务状态"""
        status = self.get(file_path)
        if not status:
            return None

        # 更新字段
        for key, value in kwargs.items():
            if hasattr(status, key):
                setattr(status, key, value)

        status.updated_at = int(time.time())
        self._save(status)
        return status

    def _save(self, status: TaskStatus) -> None:
        """保存状态到文件和内存"""
        task_id = status.task_id
        state_file = self._get_state_file(task_id, status.input_path)

        with self._lock:
            # 状态为 completed 或 failed 时，保留在内存缓存中，但删除文件
            if status.status in ("completed", "failed"):
                # 更新内存缓存，保留状态以便查询
                self._cache[task_id] = status
                # 删除状态文件（不需要持久化）
                if state_file.exists():
                    state_file.unlink()
                return

            # 保存到文件
            state_dir = self._get_state_file(task_id, status.input_path).parent
            state_dir.mkdir(parents=True, exist_ok=True)

            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(status.model_dump(), f, indent=2)

            # 更新内存缓存
            self._cache[task_id] = status

    def recover_all(self) -> list[TaskStatus]:
        """恢复所有未完成的任务"""
        recovered = []

        with self._lock:
            self._cache.clear()

            # 扫描所有 .task_states 目录并恢复任务
            # 注意：这里需要知道视频文件的位置，简化实现为扫描当前工作目录
            import glob
            state_files = glob.glob("**/.task_states/*.json", recursive=True)

            logger.info(f"扫描到 {len(state_files)} 个状态文件")

            for state_file in state_files:
                try:
                    with open(state_file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    status = TaskStatus(**data)

                    # 只恢复 pending 或 processing 状态的任务
                    if status.status in ("pending", "processing"):
                        # 检查视频文件是否还存在
                        if os.path.exists(status.input_path):
                            self._cache[status.task_id] = status
                            recovered.append(status)
                            logger.info(f"恢复任务: {status.input_path} ({status.status})")
                        else:
                            # 视频文件不存在，删除状态文件
                            os.remove(state_file)
                            logger.warning(f"视频文件不存在，删除状态: {status.input_path}")

                except Exception as e:
                    logger.error(f"恢复任务失败 {state_file}: {e}")

        return recovered

    def delete(self, file_path: str) -> None:
        """删除任务状态"""
        task_id = self.get_task_id(file_path)
        state_file = self._get_state_file(task_id, file_path)

        with self._lock:
            self._cache.pop(task_id, None)
            if state_file.exists():
                state_file.unlink()


# 全局单例
task_manager = TaskManager()
