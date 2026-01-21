"""Pydantic 请求/响应模型"""
from pydantic import BaseModel, Field
from typing import List, Optional


class ProcessRequest(BaseModel):
    """处理请求"""
    inputs: List[str] = Field(..., description="视频文件路径列表（绝对路径）")
    force: bool = Field(False, description="是否强制重新处理")


class TaskResult(BaseModel):
    """单个任务结果"""
    input: str
    output: Optional[str] = None
    percent: int = 0
    reason: Optional[str] = None


class ProcessResponse(BaseModel):
    """处理响应"""
    status: int
    content: str
    data: List[TaskResult]


class TaskStatus(BaseModel):
    """任务状态"""
    task_id: str
    status: str  # pending, processing, completed, failed
    input_path: str
    output_path: Optional[str] = None
    percent: int = 0
    reason: Optional[str] = None
    created_at: int
    updated_at: int
