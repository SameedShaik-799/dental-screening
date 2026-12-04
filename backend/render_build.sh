#!/usr/bin/env bash
set -euo pipefail

LFS_VERSION="3.7.1"
case "$(uname -m)" in
  x86_64)
    LFS_ARCH="amd64"
    LFS_SHA256="1c0b6ee5200ca708c5cebebb18fdeb0e1c98f1af5c1a9cba205a4c0ab5a5ec08"
    ;;
  aarch64|arm64)
    LFS_ARCH="arm64"
    LFS_SHA256="73a9c90eeb4312133a63c3eaee0c38c019ea7bfa0953d174809d25b18588dd8d"
    ;;
  *)
    echo "Unsupported build architecture: $(uname -m)" >&2
    exit 1
    ;;
esac

LFS_ARCHIVE="/tmp/git-lfs-linux-${LFS_ARCH}-v${LFS_VERSION}.tar.gz"
LFS_URL="https://github.com/git-lfs/git-lfs/releases/download/v${LFS_VERSION}/git-lfs-linux-${LFS_ARCH}-v${LFS_VERSION}.tar.gz"
curl -fsSL "$LFS_URL" -o "$LFS_ARCHIVE"
echo "${LFS_SHA256}  ${LFS_ARCHIVE}" | sha256sum --check --status
tar -xzf "$LFS_ARCHIVE" -C /tmp
export PATH="/tmp/git-lfs-${LFS_VERSION}:$PATH"

git lfs version
git lfs install --local
git lfs pull
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
python -m pip install -r backend/requirements.txt
