# Integrated components and provenance

Current maintained runtime: ROS2 Humble, Gazebo Fortress native DiffDrive, monocular thermal and LiDAR. Go2 descriptions, meshes, gait/RL controllers, weights and dedicated bridge packages have been removed from this project. No Go2/shared multirobot image is required by the current launcher.

- The simulation world/sensor adapter originated from local `multirobot_explore_shared` snapshot `831a20c4c92a20e30533133fc4d63146f122ccc7`, `src/legged/legged_sim`; it has been reduced to native DiffDrive and single-camera sensor setup. The original local integration provenance and private collaboration scope still apply to retained adapted code/worlds; removal of Go2 does not relicense it.
- Active Visual geometry, visibility, navigation, target memory and primitive validation worlds are maintained in `thermalnav_active`. No blanket redistribution license is asserted for retained third-party material. Existing license headers/texts remain applicable.
- ROSE2 is downloaded at a pinned commit into its separate ROS1 Noetic image at build time. Its upstream notices remain applicable.

## LineFit ground segmentation (2026-11-14 integration)

- Source: local `/home/li/rc_2027/code/fastlio_minco/src/linefit_ground_segmentation`, derived from Lorenz Wellhausen's `linefit_ground_segmentation` and its ROS2 port.
- License: BSD-3-Clause, Copyright (c) 2017 Lorenz Wellhausen; retained at `ros2_pkgs/thermalnav_active/third_party/linefit/LICENSE`.
- Adaptation: preserve the local radial-bin / line-fitting / labeling arithmetic, replace the PCL XYZ container with an internal POD/vector container, and remove the unused PCL viewer and console timing. A small C ABI serves the Python display-surface mapper. No ROS time restamping or fixed 0.2634 m sensor height from the reference robot is copied.
- Grid design follows the local `pcd_to_occupancy_map` approach (per-cell local surface and relative obstacle height, Unknown retained), adapted to online scans and camera observation. The resulting ground support is not navigation clearance.

## AWS RoboMaker Small House (Fortress adaptation, 2026-11-15)

- Source: https://github.com/aws-robotics/aws-robomaker-small-house-world, pinned commit `ff9631ca6d1db9c1ba656498151464b5ab74aafe` (ros2 branch).
- License: upstream MIT-style permission notice, Copyright 2019 Amazon.com, Inc. or its affiliates. Original LICENSE is retained beside downloaded models/photos in ignored `assets/aws_small_house/`.
- `scripts/prepare_small_house.py` preserves the existing furniture, room layout, collision meshes and image textures. Fortress adaptation expands model includes, resolves mesh URIs, removes Classic GUI layer metadata and invalid inertias from static models, and corrects portrait texture relative paths. Native thermal temperatures and six existing ThermalNav static person models are added. No upstream world generation scripts are executed.
- Large downloaded resources and the machine-specific generated world are excluded from Git; `bash start.sh --prepare-small-house` fetches the pinned commit reproducibly.
