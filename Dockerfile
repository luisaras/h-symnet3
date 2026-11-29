# Use an older Debian Buster layer to natively support the legacy .so memory alignment
FROM docker.io/library/python:3.10-slim-buster

# CRITICAL FIX: Rewrite the old EOL repositories to use the Debian archive servers for Buster
RUN sed -i 's/deb.debian.org/archive.debian.org/g' /etc/apt/sources.list && \
    sed -i 's|security.debian.org/debian-security|archive.debian.org/debian-security|g' /etc/apt/sources.list && \
    sed -i '/buster-updates/d' /etc/apt/sources.list

# Install the matching legacy background packages using the archive mirror, ignoring expired security flags
RUN apt-get update -o Acquire::Check-Valid-Until=false && \
    apt-get install -y --allow-unauthenticated \
    libbdd-dev \
    python3-numpy python3-dev python3-pip python3-wheel python3-venv \
    flex bison build-essential autoconf libtool git \
    libboost-all-dev cmake \
    graphviz \
    default-jdk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Pre-install all requirements and NVIDIA CUDA runtimes into the image system layer
RUN python3 -m pip install --no-cache-dir -r requirements.txt
RUN python3 -m pip install --no-cache-dir \
    nvidia-cuda-runtime-cu11 \
    nvidia-cublas-cu11 \
    nvidia-cudnn-cu11

# Replicate script's LD_LIBRARY_PATH environment settings globally inside the image
ENV NVIDIA_LIBS=/usr/local/lib/python3.10/site-packages/nvidia
ENV LD_LIBRARY_PATH=${NVIDIA_LIBS}/cuda_runtime/lib:${NVIDIA_LIBS}/cublas/lib:${NVIDIA_LIBS}/cudnn/lib:${LD_LIBRARY_PATH}

# CMD ["/bin/bash"]