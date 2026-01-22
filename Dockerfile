# 多架构支持: ARM64 (Mac) -> AMD64 (Linux Server)
# 构建: docker build --platform linux/amd64 -t registry.cmvideo.cn/operation-dev/auto_mask:1.0.0 .

FROM python:3.12-slim

WORKDIR /app

# 安装系统依赖
RUN rm -rf /var/lib/apt/lists/* \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    -o Acquire::RetryCount=10 \
    -o Acquire::http::Pipeline-Depth=0 \
    -o Acquire::http::ConnectionAttempts=10 \
    ffmpeg libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# 安装 Python 依赖 
RUN pip install --no-cache-dir -r requirements.txt 

# 复制应用代码
COPY . .

# 暴露端口
EXPOSE 5008

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "5008"]
