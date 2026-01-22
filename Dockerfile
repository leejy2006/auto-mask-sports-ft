# 多架构支持: ARM64 (Mac) -> AMD64 (Linux Server)
# 构建: docker buildx build --platform linux/amd64 -t auto_mask:1.0.0 .

FROM python:3.12-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 暴露端口
EXPOSE 5008

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "5008"]
