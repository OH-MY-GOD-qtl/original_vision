# 鼎行·双创战队 自瞄

项目有两个运行入口。上机前请先确认是否需要下发指令。

| 入口 | 用途 | 串口行为 |
|---|---|---|
| [auto_aim](apps/auto_aim.cpp) | 海康单相机自瞄，运行检测、解算、跟踪和瞄准闭环 | 接收姿态并下发控制指令 |
| [omni_aim](apps/omni_aim.cpp) | [双相机全向感知上机测试](#双相机全向感知上机测试)，海康优先，D435 触发模拟转向 | 默认只读串口，回执在本机模拟 |

代码在两台机器上通用：开发机是 Windows + WSL（CUDA 13 / TensorRT 11），部署机是 Jetson Orin（JetPack，CUDA 12.6 / TensorRT 10.3 / aarch64），两边只差 `trtexec` 的路径和引擎要各自重建。

## 本项目亮点

- 双相机独立采集和检测。后方目标离开视野后保留转向任务，海康单帧检出即可抢占。
- 哨兵 3V3 专用：只做命中，不做通用平台；单向流水线，模块之间只共享类型头
- 检测 `model` / `classic` 二选一：TensorRT 四关键点网络与传统色差法，下游不感知
- 全链路只用曝光中点时刻：设备时钟对时、帧时刻姿态插值、端到端延迟补偿
- 默认 11 维 EKF 跟踪，可选自适应过程噪声、匀加速和交互多模型，支持双半径、高低板、同帧多板更新和短时漏检预测
- 开火门按弹着平面横向偏差判定；空气阻力只需在 YAML 填 `air_drag_k`
- 每模块一个观察窗 + PlotJuggler 曲线；标定工具覆盖检测、内参、手眼、阻力、OpenCV 线程数
- 实测主循环 165.4fps 追平相机 165.37fps：classic 检测 1.5~3.2ms，TensorRT 端到端 3.3ms（Orin GPU 5.8ms）

## 1 功能介绍

| 模块 | 职责 |
|---|---|
| `Camera` | 海康 MV-CS016-10UC 取流，输出图像 + 曝光中点时刻；支持倒装与断线重连 |
| `Camera2` | D435 彩色取流，640×480 BGR8@60，输出 BGR 图 + 曝光中点时刻，掉线自动重连 |
| `Detector` | 图像 → 装甲板像素角点；`model` 转发 `Yolo`，`classic` 走传统色差法 |
| `Yolo` | TensorRT 四关键点网络，一次推理同时给出角点、兵种与颜色 |
| `Solver` | 四个像素角点和曝光时刻的云台姿态 → 板心局部世界坐标、板面 yaw / pitch / roll 和四维测量协方差 |
| `Tracker` | 多帧装甲板 → 唯一目标（默认 11 维 EKF，估计圆心、速度、转角、角速度、双半径与高度差） |
| `Aimer` | 圆周预瞄 + 重力/阻力/端到端延迟补偿；开火门：偏差折算到弹着面，连续达标才置 `shoot` |
| `Gimbal` | 指令 ↔ 下位机串口（115200 8N1，CRC16） |
| [Monitor](apps/omni_view.hpp) | 按曝光时刻检查帧龄和后视连续命中，判断前视是否占用 |
| [OmniController](apps/omni_controller.hpp) | 管理转向请求、抢占、回执、超时及冷却 |
| [Receiver](apps/omni_serial.hpp) | 独立读取串口，提供曝光时刻的姿态和回传有效性 |

## 2 数据流

### 单相机自瞄

```
Camera ──Frame{img, timestamp}──► Detector ──Armor──► Solver ──► Tracker ──Target──► Aimer ──Command──► Gimbal
```

- `Frame.timestamp` 是**曝光中点**，从相机一路传到跟踪，处理过程中保留原帧时刻
- `Detector` 按 `detector` 配置把帧转发给 `Yolo` 或走色差法，出口都是 `std::vector<Armor>`
- 项目中的**世界系**以小 yaw 零位为基准，随大 yaw 转动。正常跟踪时大 yaw 固定，小 yaw 到达限位后才由大 yaw 接管。
- `Gimbal::attitude_at` 按曝光中点插值小 yaw 和 pitch，主循环通过 `Solver::set_attitude` 传入弧度值。
- `apps/auto_aim` 始终收发。`tracker_test`、`aimer_test` 和 `auto_aim_test` 默认收发，加 `--offline` 后完全跳过串口。

### 双相机全向感知

```text
海康 → Detector ┬→ 有框立即抢占 ───────────┐
                └→ Solver → Tracker 状态 ──┤
D435 → Detector → 后视连续命中 ────────────┴→ Monitor → OmniController → 窗口 / 终端 / PlotJuggler
```

1. **前方优先**。海康有框或 Tracker 处于 Detecting、Tracking、TempLost 时，禁止发起后方任务。海康帧过期也不能当作前方为空。
2. **后方触发**。海康无框且 Lost 后，D435 默认连续 3 帧检出才创建一个 180° 转向任务。转向期间两路都无框仍保留任务，后方重检不会重复启动。
3. **中途抢占**。等待开始或正在转向时，海康检测到任意有效目标就请求取消，不等 PnP 成功或 Tracker 建轨。即使下一帧目标消失，也不会恢复被取消的任务。
4. **任务结束**。完成或确认停止后清空后视计数，冷却结束后从新曝光的帧重新确认。超时或任务中前视断流会进入异常状态，恢复需要新鲜前视帧和停止确认。

## 3 详细信息

### 3.1 项目环境

- 开发机：Windows + WSL，CUDA 13.3 / TensorRT 11.2.1，RTX 5060 Laptop
- 部署机：Jetson Orin（JetPack），CUDA 12.6 / TensorRT 10.3 / aarch64，`trtexec` 在 `/usr/src/tensorrt/bin/`（不在 `PATH`）
- 相机：海康 MV-CS016-10UC，USB3，1440×1080，BayerRG8；`image_flip: 180` 支持倒装；另有 D435 彩色相机（`camera2`，640×480 BGR8@60，曝光走 YAML）
- 依赖：C++17、CMake ≥ 3.16、OpenCV 4.x、Eigen3、yaml-cpp；模型检测需要 `libnvinfer` 与 `libcudart`
- 海康 MVS SDK 4.9.0.3 与 RealSense SDK 2.59.2 的 amd64 / arm64 两套放在 `third_party/camera_sdk/`，CMake 按架构自动选

### 3.2 环境安装与编译

1. 安装依赖：

```bash
sudo apt install -y git g++ cmake libopencv-dev libeigen3-dev libyaml-cpp-dev
```

- CUDA + TensorRT：开发机按 NVIDIA 官方装 CUDA Toolkit 13.x 与 TensorRT 11.x（提供 `NvInfer.h`、`libnvinfer`、`libcudart` 和 `trtexec`）；Jetson Orin 用 JetPack 自带的 CUDA 12.6 + TensorRT 10.3
- 海康 MVS SDK 4.9.0.3 已放在 `third_party/camera_sdk/hikrobot`（amd64 / arm64 两套），不用另外安装
- RealSense SDK 2.59.2 已放在 `third_party/camera_sdk/realsense`（amd64 / arm64 两套），不用另外安装；非 root 访问 D435 需把 `third_party/camera_sdk/realsense/udev/*.rules` 拷到 `/lib/udev/rules.d/`
- 串口访问：当前用户加入 `dialout` 组（`sudo usermod -aG dialout $USER`，重新登录生效）
- 辅助工具：PlotJuggler（实时曲线，UDP 9870），远程桌面可选

2. 编译：

```bash
cmake -S . -B build
cmake --build build -j
```

`CMakeLists.txt` 直接 `find_library(nvinfer / cudart)`、CUDA 头按 `/usr/local/cuda` 取，不走 `find_package(CUDAToolkit)`（WSL 的 `PATH` 上有 Windows nvcc，探测会白跑 10~25 秒）。

3. 生成 TensorRT 引擎（与 GPU 架构、CUDA、TensorRT 版本绑定，只入库 ONNX，目标机各自生成，已在 `.gitignore`）：

```bash
# 开发机（trtexec 在 PATH）
trtexec --onnx=assets/yolo/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx \
  --saveEngine=assets/yolo/Infantry-v8n-fp16-20260726.engine

# Jetson Orin（trtexec 不在 PATH）
/usr/src/tensorrt/bin/trtexec --onnx=assets/yolo/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx \
  --saveEngine=assets/yolo/Infantry-v8n-fp16-20260726.engine
```

两边都不用加 `--fp16`（TensorRT 11 已无此选项，TensorRT 10 按 ONNX 自带 FP16 权重走）；引擎 I/O 仍是 `images` 1×3×480×640 / `output0` 1×21×6300（fp32）。实测 GPU 纯算：开发机 0.49ms，Orin 5.8ms（端到端约 6.1ms）。

### 3.3 运行与测试

```bash
./build/apps/auto_aim configs/auto_aim.yaml   # 总链路，下发 mode 0/1/2
```

**只接相机时，保留 YAML 的 `com_port: "/dev/ttyACM0"`，运行测试工具时加 `--offline` 即可。** 该选项只跳过串口，仍需连接对应的相机。正式程序 `apps/auto_aim` 不支持 `--offline`。

```bash
./build/tracker_test configs/auto_aim.yaml --offline
```

下表中的五个工具都由 [Gimbal](src/gimbal.cpp) 处理串口初始化和离线行为。四个单相机工具共用[测试参数解析](test/gimbal/serial_args.hpp)，[omni_aim](apps/omni_aim.cpp) 独立解析 `--manual` 和 `--offline`。配置了 `com_port` 时，默认打开串口并读取回传，打开失败会报错。只有 `--offline` 跳过打开。若配置本身留空，则全局禁用串口。按 `q` 退出窗口。

| 工具 | 默认 | `--offline` |
|---|---|---|
| `tracker_test`、`aimer_test` | 读取回传，下发 mode 0/1 | 不打开串口 |
| `auto_aim_test` | 收发，收到首帧姿态后可发 mode 2 | 不打开串口 |
| `solver_test`、`omni_aim` | 只读取回传 | 不打开串口 |

**默认运行 `auto_aim_test` 可能下发开火指令。** 离线时以零姿态和 YAML 的 `bullet_speed` 计算，画面中的偏差无法反映云台实际对准情况。`aimer_test` 的 `fire/shoot` 显示开火门计算结果，实际下发的 `tx/mode` 最高为 1。

```bash
./build/camera_test configs/auto_aim.yaml    # 海康相机取流并显示
./build/camera2_test configs/auto_aim.yaml   # D435 彩色取流并显示
./build/detector_test configs/auto_aim.yaml  # 检测框叠加画面，打印 detect 耗时
./build/detector2_test configs/auto_aim.yaml # D435 + 检测框叠加画面，打印 detect 耗时
./build/solver_test configs/auto_aim.yaml --offline  # 只接相机，云台姿态固定为零
./build/solver_test configs/auto_aim.yaml            # 读取串口姿态，检查转动时的世界坐标
./build/tracker_test configs/auto_aim.yaml   # 绿框检测 / 深绿框滤波 / 红框击打位置
./build/auto_aim_test configs/auto_aim.yaml  # 默认收发，可下发 mode 2，推 PlotJuggler
./build/aimer_test configs/auto_aim.yaml     # 开火门：miss / aim_ms / shoot 上屏，推 PlotJuggler
./build/calibration/timestamp_check configs/auto_aim.yaml  # 时间戳链路自检
```

#### 双相机全向感知上机测试

[omni_aim](apps/omni_aim.cpp) 用真实海康、D435，默认打开串口并读取回传，加 `--offline` 跳过串口。海康持续检测、解算和跟踪，D435 只检测。程序只在内存中模拟转向任务和回执，**不会驱动云台转动或发送串口指令**。请先核对 `configs/auto_aim.yaml` 中的敌方颜色和 `com_port`，关闭占用相机或串口的其他程序。串口过期时保留检测优先级，暂停姿态解算。加 `--offline` 或端口留空时按零姿态解算。

```bash
cmake --build build --target omni_aim -j 4
./build/apps/omni_aim configs/auto_aim.yaml --manual
```

所有模式都显示双相机窗口，左侧为海康，右侧为 D435。在窗口中直接按键，按 `q`、Esc 或 Ctrl+C 退出。去掉 `--manual` 可自动模拟开始、完成和停止回执，默认开始后 1500 ms 模拟完成。两个模式都使用真实相机画面。界面的 180° 是计划角度，无法从小 yaw 回传判断大 yaw 的实际转角。

| 操作 | 应观察到的结果 |
|---|---|
| 海康和 D435 同时看到目标 | 显示 FRONT PRIORITY，任务编号不增加 |
| 前方清空并等到 Lost，后方连续检出 3 帧 | IDLE → REQUESTED，编号加一。此时让海康检出也能抢占 |
| 按 `a` 模拟开始，移走后方目标 | TURNING 保持，两路都空或后方重检都不会重置任务 |
| 让海康看到任意有效目标 | 立即进入 CANCELLING，interrupts 加一，即使随后丢框也不恢复旧任务 |
| 按 `s` 确认停止 | 回到 IDLE，冷却期间海康仍优先。冷却结束后需要新的后方连续确认 |
| 另起任务并按 `a`，前方保持空，按 `d` 模拟完成 | 完成数加一，不再继续原任务 |
| 任务期间超时或海康帧过期 | FAULT，前视恢复新鲜后按 `s` 确认停止才能恢复 |

`omni_view` 控制帧龄和确认条件。`omni_control` 中请求、转动、取消超时默认分别为 300、3000、300 ms，手动模式各阶段改用 `manual_timeout_ms`（默认 10 秒），冷却默认 1 秒。自动模式在前视恢复后模拟停止确认。后方连续有框不保证是同一目标，海康单帧误检也可能抢占。

PlotJuggler 在本机 UDP 9870 读取 JSON。对照 `front/armors`、`front/pose_valid`、`rear/hits`、`omni/front_priority` 与 `omni/turn_state`（0 空闲、1 请求、2 转动、3 取消、4 异常）。`omni/task_id` 标识最近一次任务，`omni/turn_elapsed_ms` 从请求起计时，`omni/cooldown_ms` 为剩余冷却时间。累计计数见 `omni/turn_requests`、`omni/front_interrupts`、`omni/turn_completed`、`omni/turn_timeouts`。

#### 离线回归

离线几何回归无需接相机或串口。合成灯条的颜色、传统检测参数和回退条件从 `configs/geometry_test.yaml` 读取。解算和跟踪读取 `configs/auto_aim.yaml`，其中的 `detector: model` 不会触发模型加载。测试覆盖灰度精修与整板回退、板面俯仰和自转、云台姿态变化、角点噪声、退化输入、协方差和跟踪增益。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

七个可执行文件对应八项 CTest 测试。[全向感知回归](test/omni/) 包括双路合成帧、伪终端串口和转向任务时序，可用 `ctest --test-dir build -R "^omni_" --output-on-failure` 单独运行。`tracker_motion` 和 `tracker_models` 共用 [tracker_motion_test](test/tracker/tracker_motion_test.cpp)。

- [`yaw_frame`](test/geometry/yaw_frame_test.cpp) 回放小 yaw 到达左右限位、大 yaw 接管和停止后的恢复。假设两轴同轴，3 m 单板固定在场地中。以接管为 0 ms，大 yaw 以 0.25 rad/s 转动 960 ms。分别模拟小 yaw 停在限位和等速反向回摆，两种动作均为开环假设。约 ±30° 的限位只用于 [测试配置](configs/geometry_test.yaml)，实机触发角和联动方式待确认。`yaw error` 表示当前指令与预计云台到位时刻静止板方向的角差。另用纯平移、单独自转、与参考系同向等速转动及反向转动检查 `omega`。单独运行可用 `ctest --test-dir build -V -R '^yaw_frame$'`。
- `geometry` 还用双板投影验证从 Solver 到 Tracker 的协方差传递，图像间隔为 5～8 ms。另在 3/5/6 m 下各回放 1000 帧带噪角点，比较同一关联策略启用和禁用备选解时的丢失帧数，统计 yaw 误差 P99。
- `tracker_regression` 检查固定编号、正负高差、双半径收敛、跨 ±π、同帧重复框、错误观测、断帧、重新确认和开火计时。全程只在内存中检查 Command。
- `tracker_motion` 回放静止、匀速、匀加速、急停、等半径旋转、高低板旋转和边走边转七条合成轨迹。每条 1000 帧、间隔 6 ms，跳过前 250 帧后统计圆心位置、速度、150 ms 圆心外推的均方根误差以及急停后的最大水平偏差。另外独立计算四块板逐板误差的均方根、前 250 帧启动误差、首次连续 20 帧已确认且四板误差均低于 30 mm 的时刻、已接收观测的 NIS P95。另测同兵种交叉与随机时间间隔。测试阈值对应仓库默认参数，调整配置后需重新评估。
- `tracker_models` 由 [CMakeLists.txt](CMakeLists.txt) 注册，使用 [test/tracker/motion_models.cmake](test/tracker/motion_models.cmake) 依次运行 `cv`、`adaptive`、`ca` 和 `imm`。它还检查噪声倍率、模型概率、加速度估计和超时重建。

#### 单独运行四模型对照

```bash
ctest --test-dir build -V -R '^tracker_models$'
```

**保留 `test/tracker/motion_models.cmake`**。它是受版本控制的测试脚本，生产程序不加载它。每次测试都从 [生产配置](configs/auto_aim.yaml) 读取参数，只替换 `track_motion_model`，将四份副本写入当前构建目录。默认构建目录下的 `motion_cv.yaml`、`motion_adaptive.yaml`、`motion_ca.yaml` 和 `motion_imm.yaml` 可在测试结束后删除，下次运行会自动重建。脚本不会回写生产配置。

下表为默认参数下逐板 150 ms 外推的均方根误差，单位 mm。前三列使用相同的固定扰动。最后一列为无噪声、水平加速度 0.8 m/s²、角加速度 2 rad/s² 的独立样例，按当帧可见板统计。

| 模型 | 匀加速 | 急停 | 平移并旋转 | 同时加速和加快旋转 |
|---|---:|---:|---:|---:|
| `cv` | 9.69 | 23.75 | 12.85 | 17.84 |
| `adaptive` | 9.69 | 23.75 | 12.85 | 17.84 |
| `ca` | 4.40 | 33.45 | 8.16 | 0.07 |
| `imm` | 5.13 | 29.32 | 8.41 | 4.33 |

在这些样例中，持续加速时 CA 更准，急停时 CV 误差更低。常规样例的创新较小，自适应倍率保持在 1，另有大创新用例验证它会生效。默认使用 `cv`。以上均为离线回归，不代表实机精度。

#### 圆心误差的历史对照

下表对比旧版 `b9b78e6` 和当前默认参数的合成回放。高低板样例的两组半径为 200/280 mm，高度差为 80 mm，旋转角速度为 5 rad/s。位置和外推误差均为圆心的均方根误差。参数选择也使用了这些轨迹，数据仅用于回归，实拍精度仍需验证。

| 场景与指标 | 旧版 10 维 | 11 维 |
|---|---:|---:|
| 高低板旋转，位置误差 | 76.19 mm | 5.41 mm |
| 高低板旋转，速度误差 | 0.859 m/s | 0.054 m/s |
| 高低板旋转，150 ms 外推误差 | 208.53 mm | 12.07 mm |
| 等半径旋转，位置误差 | 2.23 mm | 2.25 mm |
| 急停后最大水平偏差 | 17.82 mm | 17.10 mm |

#### 标定工具

```bash
./build/calibration/measurement_noise configs/auto_aim.yaml recording.avi  # 固定相机、静止单板录像
./build/calibration/detector_tuning configs/auto_aim.yaml  # classic 检测参数，ESC 退出
./build/calibration/thread_scan configs/auto_aim.yaml      # OpenCV 线程数扫描，填回 opencv_threads
./build/calibration/drag_fit configs/auto_aim.yaml 5,18    # 静止靶纵向偏差反解空气阻力系数 k
./build/calibration/capture configs/auto_aim.yaml configs/calibration.yaml assets/calib
./build/calibration/camera_calib configs/calibration.yaml assets/calib
./build/calibration/handeye_calib configs/auto_aim.yaml configs/calibration.yaml
```

相机是独占的，同一台相机不能同时被两个进程/实例打开（后者会打开失败）。

### 3.4 文件结构

```
apps/          单相机总链路、双相机只读上机验证
assets/        ONNX 模型（引擎按机器生成，不入库）
calibration/   标定工具与静止单板噪声估计
configs/       auto_aim.yaml 总配置、geometry_test.yaml 离线回归夹具、calibration.yaml 棋盘格几何
include/       模块头与共享类型头
src/           模块实现及内部算法，按模块编译
test/          按功能分组，保留原构建目标名和可执行文件路径
  camera/ detector/ solver/ tracker/ aimer/ auto_aim/    各模块上机工具，tracker/ 也含运动模型回归
  geometry/    几何与双 yaw 离线回放
  omni/        全向感知回归，上机入口在 apps/omni_aim.cpp
third_party/   海康 MVS SDK、RealSense SDK
vision-engineering-lessons.md  本地个人工程笔记，由 .gitignore 排除
```

### 3.5 设计要点

- **风格**：简单性四级（目标 → 架构 → 设计 → 实现）；单文件 ≤250 行、单函数 ≤80 行（相机模块除外）；可调参数只进 YAML
- **时间基准**：`Frame` 绑定图像与曝光中点，`t` 从相机一路传到 `Tracker::track` 与 `Aimer::aim`，不调 `now()`；设备戳单位 10ns、标曝光开始，帧间隔恒 6.047ms（165.37fps）；构造时预热 100 帧取最小 lag 当基准，不加传输延迟标定（与曝光时长恒等抵消）；`timestamp_check` 自检
- **坐标与角度**：云台/相机系 x 右、y 下、z 前；`yaw = atan2(x, z)` 正右，`pitch = -asin(y / ‖p‖)` 正上；`R_gimbal2world = Ry(小 yaw)Rx(pitch)`；`direction_of` / `angles_of` / `plate_rotation` / `plate_angles` 是角度换算入口；解算结果直接存世界系，`Armor::yaw` 是板面法线的世界系偏航角
- **检测**：`detector: model|classic` 二选一，两条都输出 `std::vector<Armor>`。`model` 走 `Yolo`：等比缩放 480×640（1440×1080 整除无 pad）、页锁定 NCHW；`21×6300` 解出四角点/9 类兵种/4 色，角点越界与凸四边形检查，`output_rows != 21` 构造期抛异常，白板直接返回（不做历史过滤）；`classic` 走色差阈值 → 闭运算 → 灯条筛选 → 贪心配对（得分 = 高度差 + 倾角差 + 上下错位，不含 `gap/h`），`min_armor_ratio 1.5` / `max_armor_ratio 3.5` 挡方框与跨车误配，中间图复用 `mutable` 成员缓冲，`opencv_threads` 走 YAML
- **角点精修**（`src/lightbar_refine.cpp`）在传统检测完成配对后，用灰度半高点拟合灯条中轴和端点。任一侧越界、对比度不足或位移过大，整板回退到原始四点。网络检测沿用模型角点。
- **解算**（`src/solver.cpp`）接收按左上、右上、右下、左下排列的灯条中轴端点。手眼、云台姿态和两轴偏置每帧合成一次。模型点位于板心局部坐标系的 z=0 平面，+z 指向板内。分别拟合 IPPE 的两个候选，再结合重投影残差和标称倾角选解。
- **六自由度拟合**（`src/solver_fit.cpp`）用 Gauss-Newton 联合优化世界系 `[x,y,z,yaw,pitch,roll]`。试探步越界或代价上升时最多回溯三次，每次步长减半，每个候选总共最多线性化八次。板面旋转为 `Ry(yaw + π) Rx(-pitch) Rz(roll)`。yaw 和 pitch 描述朝外法线，仰角向上为正，roll 绕板面向内法线自转，从正面看顺时针为正。退化、背面或残差超限的候选会被丢弃。没有有效候选时清零结果并置 `solved=false`。
- **投影和协方差**使用完整位姿计算 `repr`，对六维信息矩阵求逆，取 `[x,y,z,yaw]` 对应的 4×4 子矩阵传给跟踪器。跟踪器只估计板面的 yaw，跟踪框按标称倾角和零 roll 绘制。实测四角用 `project(xyz, yaw, pitch, roll)` 重建，各角度采用弧度。
- **测量权重**从 `Armor::covariance` 出发，按世界系光心到板心的单位方向，分别给垂直视线的两个轴、深度和 yaw 加上 `track_lateral_noise`、`track_depth_noise`、`track_yaw_noise`。保留原有相关性。位置两项暂沿用原方差 0.01 m²，尚未实测。
- **模块边界**：一个模块一个静态库（target 名 = 模块名），模块从 `config_path` 读取配置，`Gimbal` 可额外指定 `SerialMode::Offline`；耦合只经共享类型头（`Frame` / `Armor` / `Target` / `Command` / `angle` / `viz`）；解算失败沿 `Armor::solved` 传递，丢失超时返回 `nullopt`；相机 SDK 头只在 `camera.cpp` / `camera2.cpp` 包含（头里前置声明）；`apps/auto_aim`、`auto_aim_test`、`tracker_test` 和 `aimer_test` 调用 `Gimbal::send`
- **配置与算法**：`configs/auto_aim.yaml` 是生产可调参数唯一数据源（曝光、检测、内参、手眼、跟踪、瞄准、串口），缺项或类型错误直接抛异常；离线灯条回归用独立夹具 `configs/geometry_test.yaml`，不跟随生产调参；固定几何（4 块板、90° 间距）写在 `Target::armor_count`；`DetectorParams` 定义一次，生产链路与 `detector_tuning` 共用；检测四步公开只为调参；`center_of`、角度换算、`plate_spacing` 等重复实现收口到共享头
- **跟踪模型**默认采用 11 维 EKF `[cx cy cz vx vy vz θ ω r0 r1 dy]`。圆心匀速，转角匀角速度，三轴加速度及角加速度分别作为连续白噪声。半径和高度差在预测时保持不变。观测仍是世界系 `[x,y,z,yaw]`。
- **局部运动**　`Target::velocity` 是圆心在局部世界系中的坐标变化率。设 `d` 为从目标圆心指向 0 号板的向量，`theta` 是 `atan2(d.x, d.z)` 对应的连续相位。模型假设该径向与板面朝外法线的水平投影同向。当局部坐标轴方向固定，目标只做平移时，视线角可以改变，径向角保持不变。
- **目标角速度**　`omega` 估计局部世界系中 `theta` 对时间的导数，单位 rad/s，绕 +y 轴从 +z 转向 +x 为正。在共用竖直轴方向的平面运动中，理论相对角速度等于目标在场地系中的自转角速度减去小 yaw 零位在场地系中的航向变化率。后者包括底盘转向及大 yaw 相对底盘的转动。电控回传的小 yaw 轴角速度不参与这个相减。滤波器通过多帧板心位置与板面朝向估计 `omega`，估计值会受到噪声和滤波滞后的影响。
- **接管期间的外推**　Aimer 按 `latency + flight` 外推局部轨迹，会把飞行期间的参考系转动也计入预测。大 yaw 停止后，滤波器需要时间消除残余速度。仅靠小 yaw 角度、轴角速度和目标观测无法独立确定大 yaw 的转动量。
- **过程噪声**默认固定。设置 `track_motion_model: adaptive` 可按本帧已接收观测的平均 NIS 除以 4，限制在 1 至 `track_adaptive_max_scale` 倍后按时间常数平滑，用于下一帧预测。无匹配时倍率回落。通过 `quality/noise_scale` 检查。
- **可选运动模型**在 `src/tracker_motion.cpp` 实现。`ca` 增加三轴加速度和角加速度，使用白噪声加加速度的积分协方差。`imm` 让 CV 和 CA 按转移率与实际帧间隔交互，使用融合先验统一关联，再以各分支的创新似然更新概率。两支使用相同板号和观测，任一更新越界时放弃本次更新。输出加速度参与位置、朝向及速度外推。通过 `quality/ca_weight` 查看 CA 概率。
- **板号和几何**在每次建轨时重新确定。取最近的有效板为 0 号，沿 yaw 正向每 90° 编一块。0/2 号半径为 `r0`，1/3 号为 `r1`。世界系 y 向下，`cy` 是两组板的中间高度，`dy = y奇 − y偶`。偶数组在 `cy − dy/2`，奇数组在 `cy + dy/2`。只见一块静止板时无法唯一确定圆心与半径，未观测到的几何量依赖初值。
- **关联**先检查同兵种、角度和位置。横向门限为 180 mm，沿视线方向按解算方差放宽，最大 450 mm。用四维创新的 NIS 过滤异常值，按 `NIS + log(det(S))` 排序，避免高方差候选仅因 NIS 小而胜出。每个检测框先在 IPPE 双解中择一，再对每个板号只保留一项。首次建轨使用单帧首选解。确认前，若所有匹配都只能依赖与首选解偏航相差超过半个角度门限的备选解，就按匹配最好的检测框的首选解重新建轨，避免首帧错解一直被后续预测强化。所有关联基于同一先验，按板号重新线性化并逐板更新，超出半径和高度差范围的更新会被拒绝。
- **跟踪状态**从 `Detecting` 开始，连续命中 `track_confirm_frames` 帧后进入 `Tracking`。确认前漏检立即丢弃。确认后短时漏检进入 `TempLost`，只返回预测，`unseen_s` 记录距上次观测的秒数。距离上次有效观测超过 `track_reconfirm_ms`（80 ms），或从 `TempLost` 恢复时最大 NIS 超过 `track_reconfirm_nis`（9.49），匹配成功后保留滤波状态和板号，重新从 `Detecting` 计数。超过 `track_max_lost_ms` 时先清除旧轨迹，当帧有观测即可重新建轨。重复或倒序时间戳会中断跟踪。`Lost` 返回空。
- **估计质量**随 `Target::quality` 输出。两组半径和高度差的标准差均低于 30 mm 时 `geometry_ready` 为真，角速度标准差低于 0.5 rad/s 时 `rotation_ready` 为真。两项仅描述滤波器对自身估计的不确定度，不能保证物理模型正确。`observed` 表示本帧有新观测（含建轨），纯预测帧为假。
- **瞄准**：两段式预瞄给初值，重力 $\frac{1}{2}gt^2$ 抬高瞄准点后按抬高后的弹道距离迭代 `flight` 至自洽（等价于倾斜弹道用仰角算水平速度），预瞄时刻取 `flight + latency_ms`（曝光中点到云台到位含处理、串口、云台响应）；先用当前正面的板估算飞行时间，再按预计弹着时刻选板；`air_drag_k` 非 0 时用 $t=(e^{kd}-1)/(kv_0)$；`yaw_vel` / `pitch_vel` 与 `yaw_acc` / `pitch_acc` 对预瞄模型 5ms 中心差分（不用帧间差分，换板会出假尖峰）
- **开火门**只在 `Tracking` 且角误差小于 90° 时允许计时。距离在配置范围内、弹着面偏差小于 `fire_miss_mm` 并连续满足 `fire_delay_ms` 才置 `shoot`。未确认、纯预测、丢失或对准条件中断都会立即停火并清零。相邻曝光中点间隔超过 `fire_max_frame_gap_ms`（默认 10 ms）时，即使仍在跟踪同一目标，也从恢复后第一帧有效对准重新计时。无目标时按 `lost_hold_ms` 和 `return_deg_per_s` 停留、归零。
- **通信**：收发定长帧 28/29 字节、帧头 `'DX'`、小端、CRC16（0x8408 / 0xFFFF）；非阻塞读写，`com_port` 留空即离线模式；详见 3.8
- **可观测性**：八个测试工具按流水线切分；`solver_test` / `tracker_test` / `auto_aim_test` 看估计量，`camera_test` / `camera2_test` / `detector_test` / `detector2_test` 看原始结果，`aimer_test` 看开火门；配色统一收在 `viz.hpp`（测试工具和双相机观察窗共用），`calibration/` 就地画提示；PlotJuggler 键表见 3.9
- **当前边界**：取流 → 检测 → 解算 → 跟踪 → 弹道 → 开火门 → 串口收发已闭环；`yaw_acc` / `pitch_acc` 二阶前馈已接；其余待标定项见文末

### 3.6 相机模块

- `Camera` 和 `Camera2` 各自负责开流、取帧、重连和对时。两者只共享 `include/frame.hpp` 中的 `Frame`，每次 `read()` 成功返回一张 BGR 图及其曝光中点时刻
- 像素格式固定 `BayerRG8`，用 `COLOR_BayerRG2RGB`（本机相位与 OpenCV 命名相反，换 `BayerRG2BGR` 红蓝互换）
- `image_flip: 180` 取流后转 180°（在转码之后翻，不能翻 `bayer_`），下游按正装处理，约 1ms/帧
- 海康首次打开失败直接抛异常。运行时单次取帧等 500ms，超时、残帧或图像尺寸信息异常时在原管线上重试一次。连续两次取不到有效帧或发生设备断开、USB 读写错误时，释放旧句柄，等 100ms 后按原序列号重开并重新配置。像素格式不符、参数不支持等错误直接抛给调用方
- 海康每次开流前下发曝光和增益，读回实际 `ExposureTime`。开流后用 100 个有效帧预热对时，按读回的曝光时长计算曝光中点
- 用 `camera_test` 验证重连：画面正常后拔下海康相机，看到“正在重连”再插回同一台，确认出现“已恢复取流”、画面继续刷新且帧率恢复；等待重连时预览线程无法处理 `q`，可用 `Ctrl+C` 退出
- 先 `memcpy` 进 `bayer_`（0.25ms）→ `FreeImageBuffer` → `cvtColor`：Orin 上 Bayer→RGB 长尾 9~13ms，占着 SDK 缓冲会丢帧
- `~Camera` 只 close 自己句柄，不调 `MV_CC_Finalize()`（会拆掉同进程其它实例）
- `timestamp_check` 看帧间隔、到手延迟与时钟漂移；帧间隔 12.094 / 24.188ms（6.047ms 整数倍）才是真丢帧
- `Camera2`（D435 彩色）：彩色流默认档只有 30fps，显式开 640×480 BGR8@60 直出（与 `Camera` 输出同序，免转码）
- D435 曝光 `d435_exposure_ms`：0 自动、>0 手动，代码里乘 10（SDK 单位 0.1ms）；开流后显式重设全局时间/白平衡/自动曝光（设备选项跨进程保留），手动曝光超过帧周期实际会掉帧
- D435 时间戳用 global 域 `get_timestamp()`（读出开始，主机系统时钟 ms）减 `FRAME_TIMESTAMP - SENSOR_TIMESTAMP` 得曝光中点，每次开流都重新记录系统时钟与 steady_clock 的零点差
- D435 跳过全局时间尚未就绪或缺少任一时间戳元数据的帧。连续收到这类帧达到 1 秒时，`read()` 抛出时间戳异常。只有时间戳有效才拷贝图像，拷贝时保留源图和目标图各自的行跨度
- D435 首次打开失败会抛异常。运行时队列只留最新一帧，单次超时再等一次。连续两次各等 500ms 仍无帧，或遇到设备断开、底层 I/O 异常时，`read()` 释放旧管线和队列，等 100ms 后按原序列号重试开流，重新下发相机参数。SDK 开流本身也可能等待设备，`read()` 会阻塞到恢复取流或遇到无法重试的错误
- 用 `camera2_test` 验证重连时，等画面正常后拔下 D435，看到“正在重连”再插回同一台。确认出现“已恢复取流”、画面继续刷新且帧率恢复。等待重连时预览线程无法处理 `q`，可用 `Ctrl+C` 退出

### 3.7 标定

#### 角点与位置验证

1. 固定一块已知位置的矩形板，分别在近处和远处运行 `./build/solver_test configs/auto_aim.yaml --offline`。绿框表示解算成功，橙框表示拒绝，洋红线表示板面朝外法线的投影。用 `refine_radius_px: 0` 关闭精修做对照。默认搜索半径 2 px，内外灰度差下限 `refine_min_contrast` 为 25。
2. 对照实测板心，分别看坐标均值偏差、抖动和拒绝比例。终端的 `yaw` 和 `pitch` 是板心方向。`board_yaw`、`board_pitch` 和 `board_roll` 是板面姿态，单位为度。`repr` 是四个角点中最大的像素误差。`sigma_xyz` 与 `sigma_board_yaw` 是单帧估计的标准差。每累计 100 个只检测到一块板的帧，打印成功数和有效样本的 xyz、距离、方位及板面朝向均值与标准差。无检测和多板帧不计入分母。
3. 接入串口后去掉 `--offline`，固定目标、底盘和大 yaw，只转小 yaw 和 pitch。比较各姿态下同一板心的局部世界坐标。再固定云台，绕板面法线转动板子，观察 `board_roll` 是否随之变化，板心和法线是否稳定。
4. `armor_tilt_deg: 112` 对应标称法线仰角 22°。新增的 `solver_pitch_sigma_deg: 15` 控制选解时对标称角度的偏好，越大越弱。两者都不限制拟合范围。远距离、接近竖直或实际倾角偏离标称值较多时，单帧平面双解仍可能混淆。
5. `solver_corner_sigma_px` 当前 0.5 px，是单个角点每个分量的标准差初值。`solver_max_error_px` 当前 5 px，比较拟合后最大角点残差。六自由度拟合可以把单点偏差分摊到四角，门限偏宽时可能接受位置明显错误的结果。实拍时同时对照板心真值和拒绝率。局部协方差无法覆盖标定偏差、错误选解或系统性端点偏移。

#### 标定工具

- **检测参数**：`detector_tuning` 实时调 `classic` 全部参数（左图叠加灯条与配对，右图闭运算二值图），ESC 打印可粘贴的 YAML；`model` 只有 `score_threshold`
- **相机内参**：`capture` 摆 15~20 个姿势（画面四角/中心、远近、两轴倾斜 20~40°；角点识别到才允许存图）→ `camera_calib` 逐张打印重投影误差并输出 `camera_matrix` / `distort_coeffs`；棋盘格几何在 `configs/calibration.yaml`（`pattern_cols` / `pattern_rows` 是内角点数，`square_mm` 边长），平均重投影 <0.5px 可用。改了 `image_flip` 必须重标或手工镜像（$c_x\to W-1-c_x$、$c_y\to H-1-c_y$、$p_1,p_2$ 取反，$k_1,k_2,k_3$ 不变）
- **手眼标定**时固定棋盘格、底盘和大 yaw，采样时只转小 yaw 和 pitch，避免触发大 yaw 接管。`com_port` 指向电控，工具只读串口。在 `handeye_calib` 中按 `s` 采 8~15 组（两轴各动 ≥5°、棋盘格完整在画面内），按 `d` 撤销，按 `q` 解算。检查 roll 分离度 <0.05、重投影 <1px。填入标定结果后跑 `solver_test` / `tracker_test`。`pitch_axis_offset_mm` 只有 z 分量，x/y 是规范自由度（工具固定 0）。
- **弹道阻力**：静止靶 3~7m 各 10 发取**纵向**中位数（横向受 yaw 与风影响），距离误差 <5cm，先填实测 `bullet_speed`；`drag_fit configs/auto_aim.yaml 5,18 7,52` 反解 $k$ 与逐组残差，RMS >10mm 判不是纯二次阻力；一维解析式比二维保守约 35%，得到的是有效系数（不是 $C_d$），填入 `air_drag_k` 即可

### 3.8 下位机通信

`Gimbal` 独占串口（默认 `/dev/ttyACM0`，115200 8N1），双向定长帧，小端、无填充、帧头 `'DX'`：

| 方向 | 长度 | 内容 |
|---|---|---|
| 电控 → 视觉 | 28B | 小 yaw 角和小 yaw 轴角速度、pitch 角和角速度、弹速、id |
| 视觉 → 电控 | 29B | mode（0 不控制 / 1 控制不开火 / 2 控制并开火）、相对小 yaw 零位的目标 yaw、目标 pitch 及两轴一二阶导 |

- CRC16 查表右移、反射多项式 `0x8408`、初值 `0xFFFF`、无最终异或（`"123456789"` → `0x6F91`）
- 读非阻塞排空取最新帧；写非阻塞，电控收不下就丢，靠帧头 + CRC 重对齐；析构前 `tcdrain` 保证最后的 mode 0 发出
- 带宽 200Hz × 28B = 5.6kB/s（115200 单向上限 11.5kB/s），物理上限约 410Hz
- 小 yaw 零位随大 yaw 转动，回传帧没有独立的大 yaw 角度或角速度。
- `omni_aim` 默认只读取 28B 回传帧。现有协议没有大 yaw 转向任务编号、取消和完成回执。界面中的任务编号由视觉端生成，小 yaw 回零不能作为转向完成的依据。
- 视觉内部统一使用右手系，x 向右、y 向下、z 向前。yaw 向右为正，pitch 向上为正。只有 [gimbal.cpp](src/gimbal.cpp) 在串口边界适配电控符号，接收时对 yaw 和 yaw_vel 取反，发送时对 yaw、yaw_vel 和 yaw_acc 取反，pitch 及其导数直传。PlotJuggler 的 `tx/` 记录转换前的视觉值。
- 前馈四项（`yaw_vel` / `pitch_vel` / `yaw_acc` / `pitch_acc`）由 `Aimer` 算出，丢失目标时全部清零；`com_port` 留空即离线模式（read 不更新姿态、send 丢弃）

### 3.9 实时曲线

`auto_aim_test` 用 UDP JSON 把全链路量推到 PlotJuggler（`Streaming → UDP Server`，端口 `9870`，格式 JSON），默认读取回传并下发指令。只看曲线时加 `--offline`。键名按前缀分组：

| 前缀 | 键 |
|---|---|
| `loop/` | `fps` |
| `detector/` `solver/` | `armors` / `solved` `max_px` `dual` `cost_gap_px2` `depth_sigma_m` `yaw_sigma_deg`（首块解算成功的板，双解代价差取绝对值） |
| `assoc/` | `invalid` `unit` `angle` `distance` `rejected_nis` `duplicate` `update_failed` `accepted` `alt`（按框统计，alt 为成功更新中使用备选解的数量）`max_nis`（成功更新的最大先验 NIS） |
| `target/` | `x` `y` `z` `dist` `yaw_deg` `pitch_deg`（本帧观测） |
| `quality/` | `noise_scale` `ca_weight` `r0_sigma_m` `r1_sigma_m` `dy_sigma_m` `omega_sigma_rad_s` `geometry` `rotation` `observed` |
| `predict/` | `dist`（0 号板距离）`theta_deg` `omega_deg` `r0` `r1` `dy`（m）`state`（0 丢失、1 待确认、2 跟踪、3 纯预测）`unseen_ms` |
| `tx/` | `mode` `shoot` `is_empty` `yaw_deg` `pitch_deg` `dist` `yaw_vel_deg` `pitch_vel_deg` `yaw_acc_deg` `pitch_acc_deg` |
| `gimbal/` | `sample_gap_ms`（最近串口记录距曝光中点的时间，-1 表示无记录）`yaw_deg` `pitch_deg` `yaw_vel_deg` `pitch_vel_deg` `bullet_speed` |
| `err/` | `yaw_deg` `pitch_deg`（`tx` 减 `gimbal`） |
| `fire/` | `miss_mm` `miss_med_mm` `miss_max_mm` `err_deg` `aim_ms` `shoot`（整组由 `aimer_test` 推送，该工具还推送 `tx/mode` 和 `tx/dist`） |

`predict/theta_deg` 的单位为 °，`predict/omega_deg` 的单位为 °/s，`quality/omega_sigma_rad_s` 的单位为 rad/s。`gimbal/yaw_vel_deg` 记录小 yaw 轴角速度，`tx/yaw_vel_deg` 记录指令前馈角速度，两者的单位均为 °/s。`solver/` 和 `target/` 对应第一块成功解算的板的单帧首选解，跟踪器实际更新时可能选用备选解。`solver/solved` 表示本帧有解算结果，`quality/observed` 表示跟踪器接收了有效观测。短时漏检时仍可能有 `predict/` 数据。

**双相机曲线**由 `omni_aim` 推送到同一 UDP 端口。感知和转向分别记录，例如后视目标消失时，`omni/rear_candidate` 可降为 0，同时 `omni/turn_state` 仍为 2。

| 键 | 含义 |
|---|---|
| `gimbal/opened`、`gimbal/enabled` | 分别表示串口已打开、回传读取已启用。默认模式为 1、1，离线为 0、0。回传是否有效看 `gimbal/rx_valid` |
| `front/state` | -1 前视过期，0 Lost，1 Detecting，2 Tracking，3 TempLost |
| `omni/state` | 0 前视不可用，1 前视优先，2 后视不可用，3 无目标，4 后视确认中，5 后视候选 |
| `omni/turn_state` | 0 空闲，1 等待开始，2 转向中，3 等待停止，4 异常 |
| `omni/turn_angle_deg` | 任务配置角度，实际大 yaw 角度尚无反馈 |
| `omni/front_interrupts` | 海康触发取消的累计次数，可用来检查单帧抢占 |

### 3.10 配置

`configs/auto_aim.yaml` 是唯一一份相机参数，也是生产总配置；`configs/geometry_test.yaml` 包含离线灯条参数和双 yaw 回放条件；`configs/calibration.yaml` 只放棋盘格几何。相机 2（D435）段只有 `d435_exposure_ms`（0 自动 / >0 手动 ms）。检测段 `detector` 选前后端，`model_path` 指引擎、`score_threshold` 是置信度下限；`detector: classic` 时灯条参数生效。

运行 `omni_aim` 时还需保留 [总配置](configs/auto_aim.yaml) 中的两组参数。自动和手动模式共用这份配置，时间单位为 ms。

| 配置段 | 参数和默认值 |
|---|---|
| `omni_view` | 帧龄上限 `max_age_ms=100`，后视确认间隔上限 `rear_max_gap_ms=50`，连续帧数 `rear_confirm_frames=3`，串口时效 `serial_max_age_ms=50` |
| `omni_control` | `turn_angle_deg=180`，`request_timeout_ms=300`，`turn_timeout_ms=3000`，`cancel_timeout_ms=300`，`cooldown_ms=1000` |
| `omni_control` 模拟回执 | 自动模式 `simulated_turn_ms=1500`，须小于转向超时。手动模式每阶段使用 `manual_timeout_ms=10000` |

从旧配置升级时需同步 [总配置](configs/auto_aim.yaml) 的跟踪段和 `fire_max_frame_gap_ms`。将原来的 `track_measure_noise` 分别填入 `track_lateral_noise` 和 `track_depth_noise` 可以保持原有位置方差。`track_process_noise` 为 CV 的加速度谱密度，单位 m²/s³。`track_jerk_noise` 为 CA 的加加速度谱密度，单位 m²/s⁵。配置会在构造时校验，包括未启用模型的字段。仅查看两条圆周和状态变化时，运行 `./build/tracker_test configs/auto_aim.yaml --offline`。

#### 静止单板噪声估计

运行 `./build/calibration/measurement_noise configs/auto_aim.yaml recording.avi`。也可将文件名换为 `frames/%06d.png`。输入使用与 Camera 输出方向、分辨率和内参一致的画面。固定相机和单块板，按距离、侧视角分段录制，每段至少保留 100 帧有效样本。

工具只接受单板解算帧，围绕圆均值展开 yaw，按角度门限排除明显错解。从样本协方差扣除平均解算协方差，输出横向、深度、yaw 的额外方差估计。零表示分辨不出额外噪声，配置仍须为正。先检查保留比例和多段结果，再用独立录像验证。静态重复性无法衡量系统偏差、运动模糊和时序误差，工具不会改写配置。

## 4 未来优化方向

- 全向感知需与电控约定转向请求、取消、任务编号和完成反馈，再上机验证真实转动期间的海康抢占及控制权交接。
- 现场标定：`latency_ms`（当前 12.0 是估值）、`fire_miss_mm` / `fire_delay_ms`、`solver_corner_sigma_px` / `solver_max_error_px`（当前 0.5 / 5.0，需实拍确认）、`track_lateral_noise` / `track_depth_noise` / `track_yaw_noise`、`air_drag_k`（当前 0）
- 整机建模：用实拍数据验证双半径、高度差的收敛时间和关联门限。当前假设四块板沿圆周 90° 均布，对向板等高、等半径
- 自启动：还没有自启脚本与 `.desktop` 配置（可参考 sp_vision_25 的 `autostart.sh` + `screen` 方案）
- 核实 `image_flip: 180` 与 `camera_matrix` 是否匹配
- `Tracker` 会跳过 `alive=false` 的板。两种检测器目前都沿用默认值 true，尚未从检测结果推断存活状态
- 全工程 `clang-format -i` 未做

