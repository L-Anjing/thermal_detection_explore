# ThermalNav

面向 Detection-Aware Autonomous Exploration 的 SCOUT MINI 科研工程。提供 `start_gazebo.sh` 和 `start_isaacsim.sh` 两个启动入口，共用 `scripts/start_common.sh` 配置解析、同一套地图、候选生成、二维导航与安全执行。Gazebo 用于本地回归，Isaac Sim 由独立服务器工程提供 ROS2 传感器接口。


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

保留 `teaching_building` 与 `small_house` 场景。Small House 资源未准备时，通过 `start_gazebo.sh --prepare-small-house` 显式下载；教学楼启动不需要这一步。当前 Gazebo Odometry 来自**模型位姿，不是 LiDAR SLAM**；LiDAR 是 MID-360 视场的场景碰撞射线近似。

### Isaac Sim 仿真：服务器算法侧构建

Isaac Sim 的安装、场景、机器人、传感器及 Semantic-to-Thermal 属于独立的 `thermal_isaac_sim/` 工程。本仓库只构建算法和配置包，不安装、编译或管理 Isaac Sim，也不读取其 API、USD 或语义真值。

```bash
bash config/docker/build.sh rose2
colcon build --base-paths . ros2_pkgs/thermalnav_active \
  --packages-select thermalnav_demo thermalnav_active \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF
source install/local_setup.bash
```

先由仿真端启动 Isaac Sim Headless，再运行本仓库的 `start_isaacsim.sh`（内部使用 external 模式）。算法与仿真需使用一致的 ROS_DOMAIN_ID，并能通过 DDS 通信。该服务器端到端流程尚未验收，状态为 **NOT RUN**。

## 3. 运行测试：四个常用命令

以下命令均在工程根目录执行；测试使用已 source ROS2 和 `install/local_setup.bash` 的终端。每轮实验使用新的输出目录，避免混入已有数据。

### ① Gazebo：拉起仿真，消息就绪后启动算法

```bash
bash start_gazebo.sh --gui --scene teaching_building
```

启动顺序：检查/复用 Gazebo 镜像与场景 → 拉起 Gazebo 和 ROS 桥接 → 实际收到传感器消息且时钟/TF 就绪 → 启动 ROSE2、地图、规划、执行节点及可选 RViz。退出时停止本轮拥有的 Gazebo 与算法进程。

自动 360° 启动扫描的模块、配置、状态分支和专用测试已删除。机器人直接进入正常建图与 NBV，任务自身的 LOOK、MOVE 对齐和真实新热帧验收保留。

普通默认仍为二维正式探索：异步 C++ NBV、ROSE2、`racer_route_v1`、`v1_b`、平滑/RPP；Search Belief、Mock、Detection Shadow、Hybrid、Prefetch 均默认 OFF。未指定场景时默认 `small_house`，Gazebo 默认仿真倍率 0.6。需要概率搜索或三维显示时，在同一命令前设置下文研究开关，不另设启动入口。

### ② Isaac Sim：只订阅外部仿真，消息就绪后启动算法

```bash
bash start_isaacsim.sh --gui
```

启动顺序：连接 ROS2、创建传感器订阅 → 等待实际消息及推进中的时钟/TF → 启动 ROSE2、地图、规划、执行节点。脚本不会拉起 Isaac Sim、Gazebo 或仿真桥接，不会停止外部仿真；场景、倍率和机器人初始状态由仿真端管理。消息就绪后会启动作为算法服务的 ROSE2 容器。

两个入口都等待 YAML 配置中的 Odometry、LiDAR PointCloud2、Thermal Image、CameraInfo、IMU，以及推进中的 `/clock` 和 `odom` 到 base / LiDAR / optical frame 的 TF 连通。只有话题名称或订阅数量不算就绪，必须由订阅回调实际收到消息。终端显示已收到/缺失的话题、时钟状态及缺失 TF；默认等待 100 秒，超时退出且不启动后续算法。进入算法后继续按消息采集时刻检查 TF 和图像有效性。

Isaac 入口默认打开 RViz2，并使用 `HYBRID_WORLD_ENABLED=true`、`HYBRID_PROFILE=thermal`：显示三维占据和实际可见表面的彩色热属性，正式 NBV 仍为 `v1_b`。需要后验更新或候选影子比较时，可分别指定 `HYBRID_PROFILE=belief` 或 `utility`。批量测试用 `--headless` 显式关闭 GUI；`HYBRID_WORLD_ENABLED=false` 可显式关闭三维模型。external 模式不使用 Gazebo Kelvin 检测器。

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

两个入口共用 `--gui/--headless`、`--stage`、`--robot-config`、`--console`、`--dry-run` 等参数，各自固定仿真模式；Gazebo 的 `--scene` 用于选择本机场景，Isaac 的场景由外部仿真端管理。根目录旧 `start.sh` 已移除；共享配置逻辑位于内部 `scripts/start_common.sh`，由两个入口调用。`--dry-run` 解析配置，不启动 ROS/Docker。Ctrl+C 停止本轮算法及其拥有的子进程；Isaac 入口不操作外部仿真进程。不以低信念或固定 IDLE 时间宣布搜索完成。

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


### 二维导航与三维热地图显示

LiDAR Segmentation BEV、Region、Frontier、A* 和 RPP 继续使用二维导航地图；Thermal 的空间属性附着在三维占据表面上，不是把二维热图简单拉高。Isaac GUI 在同一份 `pipeline.rviz` 基础上生成本轮 `rviz.rviz`，默认开启 `3D Occupancy` 与 `Thermal Surface / raw L16`，并改用可旋转的 Orbit 三维视角；原二维分割窗口和白色 BEV 保留。Gazebo 默认视图不变，不另维护第二套 RViz 源配置。

三维热表面话题为 `/thermalnav/hybrid/thermal`，只有通过 L16、标定、时间同步和遮挡检查的已观测表面才有颜色，不会启动后就给整个场景染色。热云为空时应检查相机消息、CameraInfo、图像时刻 TF、同步与融合状态；三维占据可先于热属性出现。完整目标假设、C/E/b 投影、视锥和诊断射线仍可在 RViz 中按需开启。

### 原有 v1_b 的前瞻字段

`Future` 是当前候选对未知边界后续观察机会的面积等效价值；日志中的“二步增益”来自原 `exit_lookahead`，对少量候选检查第二段安全路径，并可能给正式 utility 增加非负 bonus。两者不同；`二步增益=0.000` 表示该项在当前显示精度下约为零，不代表计算被关闭。本轮启动、显示与脚本清理未改动这些原有正式评分，也未启用三维检测收益控制。
