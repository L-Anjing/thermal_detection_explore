# ThermalNav

面向 Detection-Aware Autonomous Exploration 的 SCOUT MINI 科研工程。一个公共入口 `start.sh`，共用地图、候选生成、二维导航与安全执行；Gazebo 用于本地回归，Isaac Sim 由独立服务器工程提供 ROS2 传感器接口。

当前处于 **部分 V1 概率基线**。Hybrid Stage 3A–E 已完成本地算法实现，Detection-Aware 收益仍为 **shadow ranking**；正式选点使用 `v1_b`。工程 `v1_b`、Prefetch V2、Hybrid Stage 3 均不对应老师的论文版本编号，研究定义及 V0–V5 状态见 [method.txt](method.txt)。

## 1. 技术主线 Pipeline

```mermaid
flowchart TD
    S[LiDAR / Thermal / CameraInfo / Odom / IMU / TF / Clock] --> V[时间戳、标定、位姿与自车过滤]
    V --> M2[2D Occupancy BEV / 地面 / 净空]
    V --> TC[Thermal Coverage]
    V --> M3[3D 稀疏 Occupancy / 热表面属性]
    M2 --> R[ROSE2 / Stable Region / 通道 / Region Memory]
    R --> C[racer_route_v1 / 统一候选集合]
    TC --> N[异步 C++ NBV / v1_b 正式评分]
    C --> N
    V --> B[2D Search Belief / 3D 结构化目标信念]
    D[独立检测器的执行状态与定位测量] --> B
    M3 --> B
    B --> SH[2D / 3D 终点、路径检测收益与信息增益]
    C --> SH
    SH --> OUT[只读影子排序与诊断]
    N --> P[A* / 安全平滑 / RPP / MOVE 与 LOOK]
    P --> G[完整车身与制动检查 / C++ Command Guard]
    G --> CMD[cmd_vel / 0.3 秒墙钟租约]
```

- **感知与地图**：原始 LiDAR 自车过滤后分流，三维地图使用二维高度裁剪前的点云，二维 Navigation BEV 保持原有语义。三维后端唯一采用 C++ CPU 稀疏 8³ 体素块，Occupancy 与热表面属性共享几何键，目标信念单独存储。
- **区域与探索**：ROSE2 / Stable Region、已确认通道和 Region Memory 维护空间记忆；同一候选生成器提供 Frontier、原地 LOOK、区域补漏、目标检查及位置/yaw 候选。`v1_b` 保留几何探索、沿途/终点观察去重、有限第二步前瞻与运动代价。
- **概率搜索**：二维层保留独立栅格 Bernoulli 近似；三维层使用单目标的 absent + 未分配支撑面 + 位置×姿态×尺寸×yaw 联合质量。站、坐、躺等是假设分支，不是不同的人。有效未检出逐状态更新；三维定位正检测使用高斯定位误差与误报项，无定位正检测不补造坐标或协方差。二维旧层仍不融合正后验。
- **异步与执行**：三维建图/查询在后台工作进程完成，NBV 的 packed snapshot 携带增量地图引用。Prefetch 仅保留 V2 和 OFF 对照，默认 OFF。A*、RPP、观察验收及安全状态机不变，MOVE / LOOK 成功仍需真实新热帧；Unknown 阻挡、完整矩形车身、反应/制动扫掠与独立指令守卫继续生效。

| 数据层 | 独立语义 |
| --- | --- |
| 2D / 3D Occupancy | Free / Occupied / Unknown；三维层有 log-odds 射线更新、版本和变更范围 |
| Thermal Coverage | 相机实际观察历史代理，含明确区分的推断补盲 |
| Thermal Surface Attributes | 通过时间匹配、投影、深度缓冲和遮挡检查的实测表面热属性；均值、方差、权重和时间 |
| Search Evidence C | 潜在检测机会；检测器缺失时也可能增长 |
| Executed Evidence E | 匹配图像上的成功检测执行证据 |
| Target Belief b | 目标存在/位置的概率近似；不直接表示人数或搜索完成 |

三维射线只豁免光学原点及精确目标表面终点所在体素。确定性模型不把 Unknown 当自由空间；概率模型在 log 域累积透射，假定体素独立。检测收益 `Gdet = Σ b_i PD_i`；信息增益另定义为检测事件与单目标状态的互信息，单位 nats。路径复用 `adaptive_samples` 和视点相关性去重，预测只读，不写真实 C/E/b 或热地图。

## 2. 构建

### 公共前提

在工程根目录操作。算法侧需要 ROS2 Humble、C++17/CMake/colcon、Eigen、OpenCV、pybind11、Python 开发头文件，以及 NumPy/SciPy/YAML、rclpy、TF2、cv_bridge、vision_msgs、sensor_msgs_py 等 ROS/Python 依赖。GUI 需要 RViz2。依赖声明见 [package.xml](ros2_pkgs/thermalnav_active/package.xml)，Gazebo 镜像依赖见 [base.Dockerfile](config/docker/scout/base.Dockerfile)。

```bash
source /opt/ros/humble/setup.bash
```

主线 ROSE2 使用独立的预装 Noetic 容器，主工程仍为 ROS2；两种仿真模式都需要 Docker 和可用的 ROSE2 镜像。镜像只在首次准备或依赖变化时重建，普通启动复用。

### Gazebo 仿真：本机完整构建

```bash
bash config/docker/build.sh scout
bash config/docker/build.sh rose2
bash scripts/build_gazebo.sh
source install/local_setup.bash
```

增量修改主机节点后只需再次运行 `scripts/build_gazebo.sh`。该脚本构建 4 个包：`thermalnav_demo`、`thermalnav_active`、`thermalnav_gazebo`、`scout_description`。

保留 `teaching_building` 与 `small_house` 场景。Small House 资源未准备时，通过 `start.sh --prepare-small-house` 显式下载；教学楼启动不需要这一步。当前 Gazebo Odometry 来自**模型位姿，不是 LiDAR SLAM**；LiDAR 是 MID-360 视场的场景碰撞射线近似。

### Isaac Sim 仿真：服务器算法侧构建

Isaac Sim 的安装、场景、机器人、传感器及 Semantic-to-Thermal 属于独立的 `thermal_isaac_sim/` 工程。本仓库只构建算法和配置包，不安装、编译或管理 Isaac Sim，也不读取其 API、USD 或语义真值。

```bash
bash config/docker/build.sh rose2
colcon build --base-paths . ros2_pkgs/thermalnav_active \
  --packages-select thermalnav_demo thermalnav_active \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF
source install/local_setup.bash
```

先由仿真端启动 Isaac Sim Headless，再启动本仓库的 external 模式。算法与仿真需使用一致的 ROS_DOMAIN_ID，并能通过 DDS 通信。该服务器端到端流程尚未验收，状态为 **NOT RUN**。

## 3. 运行测试：四个常用命令

以下命令均在工程根目录执行；测试使用已 source ROS2 和 `install/local_setup.bash` 的终端。每轮实验使用新的输出目录，避免混入已有数据。

### ① Gazebo GUI：普通探索

```bash
bash start.sh --gui --scene teaching_building
```

普通默认仍为二维正式探索：异步 C++ NBV、ROSE2、`racer_route_v1`、`v1_b`、平滑/RPP；Search Belief、Mock、Detection Shadow、Hybrid、Prefetch 均默认 OFF。未指定场景时默认 `small_house`，Gazebo 默认仿真倍率 0.6。需要概率搜索或三维显示时，在同一命令前设置下文研究开关，不另设启动入口。

### ② Isaac Sim：接入已运行的外部仿真

```bash
HYBRID_WORLD_ENABLED=true HYBRID_PROFILE=utility \
  bash start.sh --simulator external --headless
```

该命令启用三维建图、热融合、结构化信念和影子排序，并自动启用二维 Detection Shadow 对照；正式目标仍由 `v1_b` 选择。external 模式不启动/停止仿真器，不使用 Gazebo Kelvin 检测器；需要 GUI 时将 `--headless` 换为 `--gui`。场景和机器人初始状态由外部仿真端设置。

### ③ 本地算法回归：Python / C++ / 搜索与安全接口

```bash
python3 -m pytest -q ros2_pkgs/thermalnav_active/tests
```

包括占据射线、相机投影、热融合、正负观测数学、失败/重复处理、影子评分、Prefetch 与导航回归。冻结实测输入的额外等价性入口为包内 `tests/replay_hybrid.py`，需要已有冻结数据；缺少数据时不能计作已验证。Gazebo 自动闭环入口为同目录 `validate_scout_pipeline.py`，其 `--seconds`、`--scene`、`--output` 可用于本机长测。

### ④ 服务器分组验证：统一 A–F 入口

```bash
python3 ros2_pkgs/thermalnav_active/tests/validate_hybrid_external.py \
  --group F --seconds 300 --layout single_occluded_seed19 --output log/server_F_300
```

验证器自行启动 external 算法进程，**不要同时运行命令②**。`--layout` 只是实验标签，不会创建或重置场景；每组开始前由仿真端重置相同布局、种子、机器人、传感器与检测器。

| 分组 | 验证内容 |
| --- | --- |
| A | 原二维正式决策，保留二维 Search 记录 |
| B | 增加三维 Occupancy |
| C | 增加三维可见性、目标假设和 Detection Model |
| D | 增加三维热表面融合 |
| E | 增加三维目标后验更新 |
| F | 增加三维终点/路径检测收益与信息增益影子排序 |

同一入口替换 A–F、300/900 秒、无/单/多目标及遮挡布局；`--plan-only` 仅打印计划和 NOT RUN。记录提交 SHA/dirty、地图规模/内存、建图/热融合/可见性/后验/NBV 耗时、CPU/RAM、整卡 GPU/VRAM、RTF、控制周期、租约停止、导航失败与检测事件。GPU 指标包含仿真资源竞争，不等同算法独占开销。

## 4. 补充说明

### 配置与研究开关

| 入口 | 用途与默认行为 |
| --- | --- |
| `SEARCH_BELIEF_ENABLED=true` | 开启二维 C/E/b；不改变选点 |
| `MOCK_SEARCH_SENSOR_CONFIG="$PWD/ros2_pkgs/thermalnav_active/config/mock_search_sensor.yaml"` | Gazebo 独立模拟检测；自动开启 Search 与执行跟踪，**external 禁用** |
| `DETECTION_SHADOW_ENABLED=true` | 开启二维影子排序，并自动开启 Search 与执行跟踪；Mock 不会自动开启该排序 |
| `HYBRID_WORLD_ENABLED=true` | 开启三维后台世界模型 |
| `HYBRID_PROFILE=occupancy\|visibility\|thermal\|belief\|utility` | 分阶段启用；utility 自动开启二维影子对照，要求异步 C++ NBV |
| `HYBRID_RESOLUTION_M` / `HYBRID_THREADS` | 三维分辨率 0.20 / 0.10 / 0.05 m，默认 0.10；线程数为正整数 |
| `NBV_PREFETCH_ENABLED=true` | 开启 Prefetch V2；默认 false，OFF 保留为串行对照 |
| `THERMALNAV_RUN_DIR` / `SIM_REAL_TIME_FACTOR` / `NBV_CPP_THREADS` | 运行目录、Gazebo 倍率、原 NBV 线程数 |

公共参数保留 `--gui/--headless`、`--simulator gazebo|external`、`--scene`、`--stage`、`--robot-config`、`--console`、`--dry-run`。`--dry-run` 解析配置，不启动 ROS/Docker。Ctrl+C 停止本轮算法及其拥有的子进程；不以低信念或固定 IDLE 时间宣布搜索完成。

| 配置职责 | 唯一维护位置 |
| --- | --- |
| 平台、传感器、外参与速度上限 | `config/robot_scout_mini.yaml` |
| 基础 NBV、热图、地面 | `ros2_pkgs/thermalnav_active/config/{nbv,thermal,ground_surface}.yaml` |
| 区域、v1_b、导航、Search、Shadow、Hybrid、Prefetch | 同目录 `target_aware.yaml` |
| 独立模拟传感器 PD、随机种子、漏检/失败/丢弃/定位噪声 | 同目录 `mock_search_sensor.yaml` |
| 唯一 RViz 与 DDS 配置 | 同目录 `pipeline.rviz`、`fastdds_udp.xml` |

配置按 `nbv.yaml` 基础参数、`target_aware.yaml` 主线覆盖及显式环境变量解析；`TARGET_CONFIG_FILE` 可指定覆盖文件。启动器生成并打印不可变的 `.runtime/target_aware_*.yaml` 路径，节点读取该文件，修改源码配置在下次启动生效。三维增量传输使用 `.runtime/hybrid_world/<session>`，正常退出清理；强杀遗留目录应在确认进程退出后处理。

### ROS2 与检测契约

| 接口 | 数据要求 |
| --- | --- |
| `/livox/lidar` | PointCloud2；有效采集时刻 TF 和真实 LiDAR 原点 |
| `/thermal/image_raw`、`/thermal/camera_info` | L16 图像、匹配标定及 optical frame；三维热融合当前要求已校正图像和零畸变 |
| `/odom`、`/livox/imu`、`/tf`、`/tf_static`、`/clock` | 沿用现有 `odom` 世界坐标；TF 支持消息时刻查询，仿真时钟持续推进 |
| `/thermalnav/search/observations` | 检测执行状态 JSON，`source=real_detector`，匹配 `image_stamp` / `optical_frame` |
| `/thermalnav/search/mock_observations` | 独立 mock 消息，显式 `source=mock`；只在获准 mock 模式接收 |
| `/thermalnav/search/detections3d` | vision_msgs/Detection3DArray，仅转换非空正检测；时间对应已接受热帧，定位和协方差按该时刻 TF 转换 |
| `/thermalnav/checked_command` → `/cmd_vel` | 带租约的已检查命令，经独立 C++ Command Guard 输出 |

JSON 状态为 `detected|valid_no_detection|error|timeout|invalid`。定位格式为 `detections:[{position:[x,y,z], covariance:3x3, frame_id:"odom"}]`，现有 mock 的 `frame` 字段同样支持。空 Detection3DArray、缺失消息和检测失败均不代表有效未检出。过期结果不更新信念；重复消息/成功执行过的相近视点不重复做 Bayesian 更新，失败可重试，重复视点正检测保留明确状态。

GT 只允许存在于独立模拟传感器/评估器，规划器不读取人体真值、人数或仿真语义。Gazebo mock 仍是静态 `person_*` 与二维 BEV 遮挡近似；传感器和机器人侧 PD 分别配置。外部合成热图的原始 L16 **不是摄氏温度**，算法不将其发布为真实温度或据此冒充人体检测器。

### RViz、模型限制与主要代码

唯一 `pipeline.rviz` 保留白色 LiDAR BEV、Region/通道、Thermal Coverage、候选/目标和路径；二维彩色 C/E/b 使用 `/thermalnav/view/` 只读显示。三维 raw cloud、Occupancy、热表面、目标假设、正定位协方差、相机视锥及诊断中心线均可独立开启，默认隐藏，受频率、步长、范围和订阅需求限制；headless 不构造三维显示消息。诊断中心线不是可见性真值。

三维支撑投影位于 `/thermalnav/hybrid/{search_evidence,executed_evidence,target_belief}`：b 为二维格内联合质量之和；C/E 的显示编码为同格假设强度均值的 `1-exp(-mean)`。OccupancyGrid 是量化显示接口，不是精确浮点概率接口；显示不写回规划状态，也不表示搜索完成概率。

| 模块 | `ros2_pkgs/thermalnav_active/` 内主要位置 |
| --- | --- |
| 感知 / 二维地图 / 热异常记忆 | `scripts/{scout_active,mapping_snapshot,native_mapping,active_core,thermal_lidar_node,target_memory}.py`、`src/geometry_mapping.cpp` |
| 二维概率搜索 / 模拟检测 | `scripts/{search_belief,mock_search_sensor,detection_shadow}.py` |
| 三维世界 / 目标信念 / 影子收益 | `src/world3d_bindings.cpp`、`scripts/{hybrid_world,hybrid_runtime,hybrid_shadow}.py` |
| 区域 / NBV / 异步 / Prefetch | `scripts/{room_manager,stable_regions,coverage_route,target_aware,thermal_centric,async_nbv,nbv_prefetch}.py`、`src/{candidate_generator,nbv_core,inspection}.cpp` |
| 导航 / 执行 / 安全 | `scripts/{path_navigation,control_executor,navigation_control,execution_observer,footprint_collision}.py`、`src/{path_smoothing,command_guard}.cpp` |

三维技术选择参考 [BAMOS](https://github.com/gokyeongryeol/BAMOS)、[OctoMap](https://github.com/OctoMap/octomap)、[Nvblox](https://github.com/nvidia-isaac/nvblox) 与 [VLFM](https://github.com/rai-opensource/vlfm)。当前只有一套 CPU 稀疏体素生产后端，没有 CUDA 后端；服务器计算规模不受本机显存约束。支撑面先验的渐进分配近似存在发现顺序敏感性，未分配质量预测 PD=0；概率射线和新颖视点累积均有独立性近似。几何/热 PD 是待校准代理，尚非真实热红外检测模型。

### 已有验证与尚未验收项

以下为 Stage 3 已有实测；本次 README 整理未重跑算法实验。

| 项目 | 结果 |
| --- | --- |
| 本地构建 / 回归 | 4 个 ROS2 包构建通过；完整回归 **440 PASS**，三维 27 项和相关启动/Prefetch 53 项复核通过（重叠，不相加） |
| 冻结等价性 | 原 6 次规划 / 48 组数组精确一致；另 3 帧真实二维输入 + 人工三维假设，经 packed/异步求解后候选、utility、目标、路径及安全数组一致 |
| Gazebo + mock + 三维影子 | 60.1 仿真秒，完成 2 MOVE，导航失败 0；接受 41 次有效未检出，存在概率约降至 0.4874；3 次失败未负更新 |
| 正观测 | 定位/无定位正更新单测通过；短测唯一正检测发生于启动早期，未进入三维后验，实际正观测闭环未验收 |
| 三维规模与后台开销 | 约 144 万已观测体素、4,770 块、体素负载约 97.7 MB（不含哈希/进程）；占据更新 P50/P95 185.9/241.8 ms，热融合 15.8/38.5 ms，可见性 1.17/14.77 ms |
| 规划与控制 | 路径影子评分约 0.98–3.44 s；控制墙钟周期 P95/P99 143.5/164.8 ms，仍需服务器及长时评估 |
| 集成验收范围 | 60 秒轮未达原验证器至少 3 次完成 MOVE 的门槛，不能标为全项 PASS；接触正控制、GUI、Isaac、GPU、300/900 秒实验 **NOT RUN** |

独立接触评估器可发布 `/thermalnav/evaluation/contact_telemetry` JSON `contacts` 事件数；缺失记 NOT RUN，不能解释为零接触。冻结输入用于严格行为等价；不同仿真轨迹仅证明对应运行事实，不证明性能因果改善或长期可靠。

既有长时问题包括 FOLLOW 无进展、安全取消后长期 SEARCHING_FRONTIER，以及规划结果过期/版本拒绝。Prefetch 历史有不改善和失败记录，默认继续 OFF。真实热检测标定、多目标滤波、搜索完整性、返航和跨 NBV 连续路径交接尚未完成；低 b 或几何/热观察覆盖不能证明无人。

本地证据保存在 `log/hybrid_stage3/`；清理和历史实验分别在 `log/mainline_cleanup/`、`log/search_belief_stage1/`、`log/detection_stage2/`、`log/nbv_prefetch_v2/`、`log/continuous_exploration_diagnosis/`，不随源码提交。VLM 已退出生产链路，本机凭据不加载、不提交。第三方来源与许可证见 [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)。
