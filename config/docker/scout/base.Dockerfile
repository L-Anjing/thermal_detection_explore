FROM ros:humble-ros-base@sha256:82a392264742a757c697c11b2ec9967dc856f60c87bd14fe2e889b0b767bf1c1
SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 -o Acquire::Retries=2 update && apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=30 -o Acquire::Retries=2 install -y --no-install-recommends \
 build-essential cmake python3-colcon-common-extensions libeigen3-dev \
 python3-numpy python3-scipy python3-opencv python3-yaml \
 ros-humble-ros-gz-sim ros-humble-ros-gz-bridge ros-humble-robot-state-publisher \
 ros-humble-cv-bridge ros-humble-vision-msgs ros-humble-message-filters ros-humble-sensor-msgs-py \
 && rm -rf /var/lib/apt/lists/*
LABEL org.opencontainers.image.title="ThermalNav SCOUT reusable ROS2/Gazebo dependencies"
