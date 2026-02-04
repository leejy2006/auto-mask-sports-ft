# 多架构支持: ARM64 (Mac) -> AMD64 (Linux Server)
# 构建: docker build --platform linux/amd64 -t registry.cmvideo.cn/operation-dev/scep-auto-mask:1.0.0 .

FROM python:3.12-slim-bookworm

# 创建用户和目录
RUN groupadd -r migu && useradd -r -g migu -m -s /bin/bash migu \
    && mkdir -p /home/migu/scep/manager \
    && chown -R migu:migu /home/migu

WORKDIR /app
RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' \
    /etc/apt/sources.list.d/debian.sources

# 安装系统依赖
ENV PYTHONUNBUFFERED=1
RUN rm -rf /var/lib/apt/lists/* \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    -o Acquire::RetryCount=10 \
    -o Acquire::http::Pipeline-Depth=0 \
    -o Acquire::http::ConnectionAttempts=10 \
    ffmpeg libgl1 libglib2.0-0 libgomp1 \
    libavcodec-extra \
    procps \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# 复制依赖文件（利用层缓存）
COPY requirements.txt .
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple \
 && pip config set install.trusted-host mirrors.aliyun.com
RUN pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu129 \
    --find-links https://mirrors.aliyun.com/pytorch-wheels/cu129
 # 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码 (分层复制以优化缓存)
COPY api/ ./api/
COPY models/ ./models/
COPY brands_mask_enhanced.py .
COPY default.json .

# 注入版本信息 (放在最后以确保前面的层被缓存)
ARG GIT_COMMIT=unknown
ARG BUILD_TIME=unknown
RUN echo "{\"git_commit\": \"$GIT_COMMIT\", \"build_time\": \"$BUILD_TIME\"}" > version_info.json

# 修改应用目录所有权
RUN chown -R migu:migu /app

# 切换到 migu 用户
# USER migu

# 暴露端口
EXPOSE 5008

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "5008"]
