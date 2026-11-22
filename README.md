# ThermalNav：SCOUT MINI + Small House + 单目 Thermal + LiDAR

最新实测结论、重复探索与等待问题、后续优先级见 [docs/STATUS.md](docs/STATUS.md)。本轮已完成增量修复与有界仿真；长期探索效率与完整搜索验收仍有未解决项。

## 主线：一键启动完整 Pipeline

```bash
cd /home/li/thermal_exploration/thermal_dete_explore
bash start_target_region_vlm.sh
```

默认打开 Gazebo 和一个 RViz，运行 **SCOUT MINI → small_house → LiDAR Occupancy BEV → ROSE2 在线 Region 分割 → Target-Aware / Region-by-Region 探索 → 事件触发真实 VLM → 安全路径平滑与前瞻跟踪**。执行、沿途观察收益预测和 RViz 使用同一条规划路径。

本机 API Key 已直接写在本地脚本 `config/vlm_local.sh` 中，启动器自动加载，**不需要在终端先 export**。文件权限为 0600，Git 与 Docker 构建上下文均忽略它；环境变量可以覆盖其中的默认值。模型为 `qwen3.8-omni-flash`，使用现有千问端点的 Responses API。

新机器需自行创建 `config/vlm_local.sh` 并填入自己的 Key；本地示例：

```bash
if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
    export DASHSCOPE_API_KEY='填入你的 API Key'
fi
export VLM_MODEL="${VLM_MODEL:-qwen3.8-omni-flash}"
export VLM_BASE_URL="${VLM_BASE_URL:-https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1}"
export VLM_API_STYLE="${VLM_API_STYLE:-responses}"
```

主线默认使用 `v1_b` 统一 Thermal/Target/Future 评分；可切换原评分做对照：

```bash
THERMAL_CENTRIC_MODE=baseline bash start_target_region_vlm.sh
THERMAL_CENTRIC_MODE=v1_a bash start_target_region_vlm.sh  # Thermal + Target / 运动时间
THERMAL_CENTRIC_MODE=v1_b bash start_target_region_vlm.sh  # 再加 Future / 分支承诺 / 二步前瞻
```

默认启用**解析前方近场补盲**，不再配置或硬编码补盲距离。每个有效热图使用实际 TF/K、测得地面、现有高度带与 AND/OR 规则计算 `d_start`，中心衔接半径为 `d_start + BEV resolution`；视场边缘按完整视锥方程解析修正。实际更新、NBV、RViz 共用同一稠密栅格模型，消除隔格采样孔和近远场断层。仅填 Free、射线遇 Occupied/Unknown 截断，侧后方只允许真实机身足迹；无 360° 圆形扩张，也不需手动校准。诊断关闭可用 `FORWARD_NEAR_FILL=false`，不会恢复旧圆形推断。

初始热扫描默认启用，角速度按用户选择为 **1.5 rad/s**，累计实际 yaw 达到 360° 后停止，并等待稳定后的有效热帧再选首个 NBV；超时 30 仿真秒。仅每次任务执行一次，已确认的狭长走廊起点跳过，起点安全时不以原地旋转漂移量拒绝扫描。碰撞、速度反馈及传感器新鲜度检查保留。`INITIAL_SCAN=false` 可关闭；本轮 NBV 同预算对照统一关闭初扫以排除混杂。1.5 rad/s 尚无单独耗时实测结论。

本轮三组 120 秒 NBV 功能对照：Baseline/V1-B 预检通过；V1-A 完成 2 MOVE + 2 LOOK，未达到至少 3 MOVE 的检查。V1-B 每米热收益提高，但转向和整次 NBV 开销尚未改善，不能宣称全面提效。详见 `docs/STATUS.md`。

三种配置共用真实热观察更新、目标记忆、安全路径与事件触发 VLM。Future 是有界机会估计，不是实际覆盖面积；V1 尚属短时预检版本，结果和限制见状态文档。

常用命令：

```bash
bash start_target_region_vlm.sh --gui       # 默认就是 GUI + small_house
bash start_target_region_vlm.sh --headless  # 不打开窗口
bash start_target_region_vlm.sh --dry-run   # 查看组合配置，不启动、不调用 API
```

默认配置：

| 项目 | 默认值 |
|---|---|
| 机器人 / 场景 | `scout_mini` / `small_house` |
| Region / 探索 | `rose2` / `target_aware` + `region_by_region` |
| VLM | 真实 HTTP，事件触发；`VLM_MAX_REQUESTS=-1`，无次数上限 |
| NBV / 初始化 | `v1_b` / 一次 360° 热扫描，1.5 rad/s |
| 导航净空 | 含轮胎矩形 `0.620 × 0.540 m`，默认外扩 `0.05 m`；检查 SE(2) 路径、转弯与制动扫掠 |
| 路径 | 安全平滑 + 前瞻跟踪；仍执行原有碰撞、Unknown 和数据新鲜度检查 |
| 仿真实时率 | `SIM_REAL_TIME_FACTOR=0.6`，用于当前主机功能验证，未代表全速实时性能达标 |
| 空闲退出 | 默认关闭固定 IDLE 超时；Ctrl+C 停止本轮运行 |
| 日志 | `log/scout_latest/`，本轮覆盖使用 |

VLM 保留冷却、去重、超时、协议校验和过期拒绝，不直接控制速度。`--gui` 中绿色细线为累计实际行驶轨迹，紫色为当前规划路径；同一个 RViz 显示原始 LiDAR BEV、Region/Portal 分割图和当前热图；主视图将累计轨迹、当前路径叠加在 thermal coverage 上。终端输出启动配置、传感器就绪、规划/执行结果、分割状态、VLM 请求及定期进度。位置与目标沿用最初的机器人朝向箭头、黄色目标点及观察方向箭头，不使用五角星或三角符号；RViz 的 LiDAR BEV 分割图仅用区域颜色区分，不显示文字、Portal、轨迹或规划线，只叠加机器人当前位置。轨迹与规划路线只显示在 thermal coverage BEV；目标位置与 ID 叠加在该视图，当前热图显示同步检测框及跟踪 ID，不显示协方差圈。显示不修改导航地图。

主线配置为 `config/robot_scout_mini.yaml`。导航使用包含轮胎最外缘的矩形 footprint，`robot.footprint_inflation_m: 0.05`（支持 0.05–0.10 m）；不叠加旧外接圆栅格膨胀或额外目标净空。A* 搜索掩码仅用于候选搜索，接受路径、原地转向及实际命令/制动尾迹均须通过完整矩形扫掠检查，Occupied/Unknown 仍阻挡。`target_aware.yaml` 的 `rectangular_footprint_enabled: false` 可回退旧模型，`start.sh` 几何 Baseline 保持原模型。修改后需要重启；不热改正在运行的测试。整体巡航目标为 **1.2 m/s**，仅在曲率、障碍或制动需要时局部调速；效率修复默认开启，可用 `EFFICIENCY_FIX=false` 回退本轮任务与跟踪逻辑。 单目热相机镜头中心标称离地 0.8 m（底盘原点离地 0.158 m，安装外参 z=0.642 m），SDF 与 TF 使用同一份配置。主要接口：`/cmd_vel`、`/odom`、`/livox/lidar`、`/livox/imu`、`/thermal/image_raw`、`/thermal/camera_info`。物理几何和惯性来自官方 SCOUT URDF，导航包络配置不替代模型参数；来源、固定 commit 与未标定参数见 `ros2_pkgs/third_party/scout_description/upstream/provenance.json`。

### 首次准备与增量构建

```bash
bash config/docker/build.sh scout
bash scripts/build_gazebo.sh
# 仅缺少 Small House 资源时执行；已有固定版本资源会复用
bash start.sh --prepare-small-house
```

普通启动直接复用现有镜像和 Small House 资源，不自动构建。`thermal_dete_explore-scout-base:humble` 保存系统依赖，普通 `config/docker/build.sh scout` 复用它，仅更新项目层；只有修改系统依赖时才显式运行 `bash config/docker/build.sh scout-base`。运行镜像为 `thermal_dete_explore-scout:local`，仿真容器为 `thermal_dete_explore_sim`。

ROSE2 使用独立的 `thermal_dete_explore-rose2:local`（固定版本官方 Noetic Python/ROS 基础镜像）；缺少时执行 `bash config/docker/build.sh rose2`。不再依赖 IPA 镜像、Action Server 或旧项目。ROSE2 源码及 Python 依赖在临时容器内存文件系统中准备，启动仍需要网络，退出自动删除。主系统保持 ROS2 Humble。IPA 部署、旧双轮平台和对应镜像已移除；SCOUT 四轮运动所需的 Gazebo 原生 DiffDrive 插件保留。

## 支线与开发工具（统一在此维护）

| 用途 | 入口 |
|---|---|
| 原 geometry-only baseline，无 VLM | `bash start.sh --gui --scene small_house` |
| baseline 的传感器检查 / 手动导航 | `bash start.sh --stage sensors` / `bash start.sh --stage navigation` |
| 教学楼场景对照 | `bash start_target_region_vlm.sh --scene teaching_building` |
| 无 API 调试，仍运行主线其余层 | `bash start_target_region_vlm.sh --mock-vlm` |
| 使用原 Region backend | `REGION_SEGMENTATION_BACKEND=baseline bash start_target_region_vlm.sh` |
| 使用原导航跟踪 | `SMOOTH_NAVIGATION=false bash start_target_region_vlm.sh` |
| 固定时长闭环验证 | `ros2_pkgs/thermalnav_active/tests/validate_scout_pipeline.py`，默认 small_house，可显式选择教学楼 |
| SCOUT URDF 适配开发工具 | `scripts/render_scout.py` |
| 可选 FAST-LIO 源码构建 | `scripts/build_lio.sh`；默认不启动 FAST-LIO |

离线 ROSE2 工具复用历史真实 LiDAR BEV，普通启动无需执行：

```bash
python3 scripts/offline/prepare_rose2_bev.py
ROSE2_DATA="$PWD/log/rose2_offline" bash config/docker/rose2/run.sh frame_000 frame_001 frame_002
python3 scripts/offline/analyze_rose2_bev.py
```

增量分割与多模态升级：主线开启稳定 Region ID 和记忆维护，ROSE2 按仿真时间每 10 秒检查更新，最小间隔 5 秒；未变化地图跳过，单请求在途。VLM 同时接收当前热图、thermal observation BEV、LiDAR Region/Portal BEV 和结构化图。区域建议默认只记录 Shadow 结果，不改变执行决策。可分别用 `STABLE_REGION_TRACKING=false`、`VLM_MULTIMODAL=false` 回退相关层；原 geometry-only baseline 仍通过 `start.sh` 启动。升级验证状态与历史 900 秒结果分开记录，不能将历史结果视为本轮验收。

单元回归与固定时长验证（会启动仿真并在真实模式下调用 VLM）：

```bash
python3 -m pytest -q ros2_pkgs/thermalnav_active/tests
source /opt/ros/humble/setup.bash
source install/local_setup.bash
python3 ros2_pkgs/thermalnav_active/tests/validate_scout_pipeline.py \
  --gui --scene teaching_building --seconds 300 --output log/scout_check
# 历史教学楼对照请显式传 --scene teaching_building
```

## 当前语义、验证结果与未解决问题

- 导航 Occupancy BEV 使用地面平面估计、相对高度阈值和三维射线证据，积分量程 **40 m**；已有 C++ LineFit 用于地面表面/相机 BEV 投影，范围 **11 m**，不向导航地图写 Free。地图容器为 **104×104 m、0.2 m/格**，这不是已知建筑边界，未测区域保持 Unknown。
- LiDAR 是真实场景碰撞射线，采用 MID-360 的 360°、−7°～52° 视场近似，尚非 Livox 非重复扫描模式，也没有真实逐点时间；FAST-LIO 未验收。主线里程计来自 Gazebo 模型位姿，包含实际滑移，属于仿真里程计而非 SLAM；编码器估计另发 `/wheel/odom`。
- Thermal BEV 显示 `/thermalnav/camera_bev` 的已观察表面历史，不是温度地图。三高度热可见性代理、可通行 Free 和真实人体确认具有不同含义。缺少可靠 LiDAR 深度时保留 bearing-only；空间确认不等于确认是真人。
- 当前区域策略是“本区有安全有效候选则优先继续”。无候选约 15 秒、不可达 frontier、连续失败或低收益可使区域进入 DEFERRED 并允许换区，约 30 秒后可重试，切换滞回约 10 秒。路径仍走全局安全 A*，未限制在当前 Region mask 内，尚非严格逐房间清空。COMPLETED 要求无待探索/不可达 frontier、无待检查目标、无暂定 Portal、热覆盖代理至少 85%，连续 3 次不同观测满足条件。
- ROSE2 仅对已测 Free 输出标签；共享目录 `.runtime/rose2_online` 传递单个最新请求/响应，坐标、原点、分辨率保持一致。等待、异常和未分配区域明确标为 provisional。Portal 继续由本工程的墙体支持及安全检查维护，上游分割不直接视作可靠门检测。

最近完成的是 **teaching_building 场景**的 900.4 仿真秒测试，墙钟 25.55 分钟，实时率 0.587；**不能当作新默认 small_house 的 900 秒验收结果**。结果在 `log/scout_900/summary.json`：

| 项目 | 实测结果 |
|---|---|
| 行驶 / 完成动作 | 115.21 m，15 次 MOVE，15 次有效观察 |
| 异常 / 接触 | 2 次 LOOK 稳定后帧等待超时，0 条底盘接触消息 |
| 真实 VLM | 25 次目标歧义请求；21 有效、3 校验失败、1 过期拒绝；17611 Token |
| ROSE2 | 205/207 次成功，中位 3.37 s、P95 4.31 s；3 张快照非 Free 标签均为 0 |
| Portal | 末次规划记录为 4 个几何瓶颈候选、2 条 logical 边界，未代表语义门验收 |
| Region ID | 相邻快照重叠区原始 ID 保持率约 71.8%、2.4%；COMPLETED Region 为 0 |
| 路径一致性 | 执行/RViz 944 条、执行/沿途收益预测 819 条，无签名差异 |
| 定位统计 | 定位轨迹峰值 4、空间确认峰值 3，不代表独立人数；结束时仅一条保留位置的轨迹最近 GT XY 距离约 0.177 m，不代表总体精度 |

当前仍未通过可靠逐房间搜索及全速实时性能验收。稳定 ID、拆分/合并别名、临时消失重关联和观察/目标历史保留已有受控测试；几何证据不足的提案仍保持 pending，不能把 ID 连续视为物理房间正确。长时记忆与真实多门口 VLM 决策仍需进一步验证，数据新鲜度等待及动作超时仍可能出现。原 geometry-only baseline 保留。

### 本轮升级验证（独立于历史 900 秒）

- 完整回归：287 项通过；SCOUT 四个包增量编译和项目镜像构建通过，复用系统依赖层。
- 150.3 秒教学楼诊断短测：真实 VLM 6 次请求，4 有效、2 因上下文变化拒绝；审计记录确认每次发送三幅独立图像和匹配坐标的结构化上下文。目标歧义及新区域不确定事件已实际触发，4 条有效建议均仅记录 Shadow。
- 同轮完成 3 次 MOVE/有效观察，行驶 9.25 m；发生 1 次动作超时，底盘接触消息为 0。执行/RViz 157 条、执行/沿途收益预测 138 条路径签名均一致。短测不代表零故障验收。
- 此轮诊断暴露启动临时分区接管过度保守的问题，已修正并新增回归；修正后的复验另见 `log/region_vlm_upgrade_retest/summary.json`，不混用前轮统计。
- 三张历史 LiDAR BEV 回放：标签侵入 Unknown/Occupied 均为 0；相关墙体证据不足时保留原分区，后两帧重叠区 ID 保持率均为 100%。这包含 pending 提案，不证明房间分离正确；旧快照缺少 thermal 原始历史，不声称已恢复它。
- 受控四通道场景已验证 Portal 候选过滤、白名单、三图传输及过期拒绝；真实仿真多门口事件与 Region Stalled 尚不作为已通过项目。

清理：已删除 IPA 部署/镜像、旧双轮模型/启动入口与过时实验日志。主线仅维护 SCOUT 平台，保留 ROSE2 所需 Noetic 基础环境、测试冻结数据及必要的 Gazebo DiffDrive 插件。其他独立项目的镜像未改动。

修正后的教学楼复验完成 **121.2 仿真秒 / 222.6 墙钟秒**：ROSE2 13/13 次成功，跳过 6 次未变化地图；完成一次正式稳定分区接管，后续 12 个证据不足提案保持 pending。真实 VLM 4 次请求，3 有效、1 过期拒绝，均为 Shadow。三张实时快照的已观察 thermal 表面历史为 3471 → 5597 → 5702 格，前一帧已观察格均保留；标签侵入 Unknown/Occupied 为 0。行驶 16.50 m，完成 1 次 MOVE/有效观察，另 1 个候选因预期区域已经观察或遮挡被原安全逻辑取消；未达到验证器的至少 3 次 MOVE 门槛，因此不能将整轮验收记为全通过。最终混合拆分/合并别名去重细节由单元回归覆盖，未再跑第三轮仿真。两轮测试进程及本项目空闲仿真容器已清理。
