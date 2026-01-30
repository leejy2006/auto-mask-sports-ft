#!/bin/bash

# 获取当前 git commit hash (short)
GIT_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

# 获取构建时间
BUILD_TIME=$(date "+%Y-%m-%d %H:%M:%S")

# 镜像名称 (可修改)
IMAGE_NAME="registry.cmvideo.cn/operation-dev/scep-auto-mask:latest"

echo "Building Docker image..."
echo "  Git Commit: $GIT_COMMIT"
echo "  Build Time: $BUILD_TIME"

# 执行 Docker build，注入 build-args
docker build \
  --build-arg GIT_COMMIT="$GIT_COMMIT" \
  --build-arg BUILD_TIME="$BUILD_TIME" \
  --platform linux/amd64 \
  -t "$IMAGE_NAME" .

echo "Done."
