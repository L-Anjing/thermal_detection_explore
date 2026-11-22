ARG SCOUT_BASE_IMAGE=thermal_dete_explore-scout-base:humble
FROM ${SCOUT_BASE_IMAGE}
COPY ros2_pkgs/thermalnav_gazebo/ /workspace/thermalnav/src/thermalnav_gazebo/
COPY ros2_pkgs/third_party/scout_description/ /workspace/thermalnav/src/scout_description/
COPY ros2_pkgs/thermalnav_active/ /workspace/thermalnav/src/thermalnav_active/
RUN source /opt/ros/humble/setup.bash && cd /workspace/thermalnav && colcon build --merge-install \
 --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF && rm -rf build log
COPY config/docker/scout/entrypoint.sh /thermalnav-entrypoint.sh
RUN chmod +x /thermalnav-entrypoint.sh
LABEL org.opencontainers.image.title="ThermalNav SCOUT MINI monocular thermal LiDAR"
ENTRYPOINT ["/thermalnav-entrypoint.sh"]
CMD ["sleep", "infinity"]
