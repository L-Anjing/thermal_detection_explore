FROM ros:noetic-ros-base-focal@sha256:4f01fa743be43da0e14ddf2ac29b5118d9c0eb4057c9761c13303b8a52fa9c4f
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*
COPY config/docker/rose2 /rose_tools
RUN python3 /rose_tools/fetch_source.py /opt/rose2/upstream && python3 /rose_tools/compat.py /opt/rose2/upstream \
 && python3 -m pip install --no-cache-dir --only-binary=:all: --target /opt/rose2/deps -r /rose_tools/requirements.txt
ENV PYTHONPATH=/opt/rose2/deps ROSE2_SOURCE_ROOT=/opt/rose2/upstream MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN /bin/bash -c 'source /opt/ros/noetic/setup.bash; python3 /rose_tools/segment.py --help'
LABEL thermalnav.rose2.preinstalled="1"
