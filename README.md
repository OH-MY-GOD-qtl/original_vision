# 鼎行·双创战队 自瞄

机器人视觉自瞄：相机 → 检测 → 解算 → 跟踪 → 瞄准 → 开火门 → 串口，全链路已闭环。代码在两台机器上通用：开发机是 Windows + WSL（CUDA 13 / TensorRT 11），部署机是 Jetson Orin（JetPack，CUDA 12.6 / TensorRT 10.3 / aarch64），两边只差 `trtexec` 的路径和引擎要各自重建。

## 本项目亮点

- 哨兵 3V3 专用：只做命中，不做通用平台；单向流水线，模块之间只共享类型头
- 检测 `model` / `classic` 二选一：TensorRT 四关键点网络与传统色差法，下游不感知
- 全链路只用曝光中点时刻：设备时钟对时、帧时刻姿态插值、端到端延迟补偿
- 10 维卡尔曼跟踪（圆心 + 速度 + 水平加速度 + 转角），环形关联门限 + 沿圆周预瞄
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
| `Solver` | 像素角点 → 世界系坐标（IPPE PnP + 手眼变换） |
| `Tracker` | 多帧装甲板 → 唯一目标（10 维卡尔曼：圆心 + 速度 + 水平加速度 + 转角） |
| `Aimer` | 圆周预瞄 + 重力/阻力/端到端延迟补偿；开火门：偏差折算到弹着面，连续达标才置 `shoot` |
| `Gimbal` | 指令 ↔ 下位机串口（115200 8N1，CRC16） |

## 2 数据流

```
Camera ──Frame{img, timestamp}──► Detector ──Armor──► Solver ──► Tracker ──Target──► Aimer ──Command──► Gimbal
```

- `Frame.timestamp` 是**曝光中点**，从相机一路传到跟踪，处理过程中保留原帧时刻
- `Detector` 按 `detector` 配置把帧转发给 `Yolo` 或走色差法，出口都是 `std::vector<Armor>`
- 云台姿态（相机光轴的世界 yaw/pitch）由 `Gimbal` 从串口回传，`Solver` 按帧时刻插值取姿态
- 只有 `apps/auto_aim` 与 `test/auto_aim_test` 下发指令；其余测试与标定工具只读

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

测试工具按流水线切在第 N 个模块，按 `q` 退出；除 `auto_aim_test` 外都只读不发，`auto_aim_test` 与 `apps/auto_aim` 一样下发 mode 0/1/2：

```bash
./build/camera_test configs/auto_aim.yaml    # 海康相机取流并显示
./build/camera2_test configs/auto_aim.yaml   # D435 彩色取流并显示
./build/detector_test configs/auto_aim.yaml  # 检测框叠加画面，打印 detect 耗时
./build/detector2_test configs/auto_aim.yaml # D435 + 检测框叠加画面，打印 detect 耗时
./build/solver_test configs/auto_aim.yaml    # 距离 / 坐标 / 角度 / 重投影误差 + 噪声统计
./build/tracker_test configs/auto_aim.yaml   # 绿框检测 / 深绿框滤波 / 红框击打位置
./build/auto_aim_test configs/auto_aim.yaml  # 全链路画面，推 PlotJuggler，下发指令
./build/aimer_test configs/auto_aim.yaml     # 开火门：miss / aim_ms / shoot 上屏，推 PlotJuggler
./build/calibration/timestamp_check configs/auto_aim.yaml  # 时间戳链路自检
```

标定工具：

```bash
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
apps/          总链路
assets/        ONNX 模型（引擎按机器生成，不入库）
calibration/   标定工具，一个文件一个标定
configs/       auto_aim.yaml 总配置、calibration.yaml 棋盘格几何
include/       模块头与共享类型头
src/           实现，与 include 同名
test/          八个观察窗
third_party/   海康 MVS SDK、RealSense SDK
vision-engineering-lessons.md  工程经验笔记
```

### 3.5 设计要点

- **风格**：简单性四级（目标 → 架构 → 设计 → 实现）；单文件 ≤250 行、单函数 ≤80 行（相机模块除外）；可调参数只进 YAML
- **时间基准**：`Frame` 绑定图像与曝光中点，`t` 从相机一路传到 `Tracker::track` 与 `Aimer::aim`，不调 `now()`；设备戳单位 10ns、标曝光开始，帧间隔恒 6.047ms（165.37fps）；构造时预热 100 帧取最小 lag 当基准，不加传输延迟标定（与曝光时长恒等抵消）；`timestamp_check` 自检
- **坐标与角度**：云台/相机系 x 右、y 下、z 前；`yaw = atan2(x, z)` 正右，`pitch = -asin(y / ‖p‖)` 正上；`R_gimbal2world = Ry(yaw)Rx(pitch)`；`direction_of` / `angles_of` / `plate_rotation` 是唯一换算入口；解算结果直接存世界系，`Armor::yaw` 是板面法线的世界系偏航角
- **检测**：`detector: model|classic` 二选一，两条都输出 `std::vector<Armor>`。`model` 走 `Yolo`：等比缩放 480×640（1440×1080 整除无 pad）、页锁定 NCHW；`21×6300` 解出四角点/9 类兵种/4 色，角点越界与凸四边形检查，`output_rows != 21` 构造期抛异常，白板直接返回（不做历史过滤）；`classic` 走色差阈值 → 闭运算 → 灯条筛选 → 贪心配对（得分 = 高度差 + 倾角差 + 上下错位，不含 `gap/h`），`min_armor_ratio 1.5` / `max_armor_ratio 3.5` 挡方框与跨车误配，中间图复用 `mutable` 成员缓冲，`opencv_threads` 走 YAML
- **解算**：模型点取灯条中轴线四端点（130×55mm，`armor_tilt_deg 112°`），`SOLVEPNP_IPPE` → 手眼 → `Ry(yaw)Rx(pitch)` 到世界系，两轴异面用 `pitch_axis_offset_mm`；解算失败 `Armor::solved=false` 不抛异常；`project()` 是逆变换只供可视化；`solver_test` 看重投影误差（<1px 干净，>3px 角点/模型有问题）与 100 帧均值±σ（供 `track_measure_noise` / `track_yaw_noise` 标定）
- **模块边界**：一个模块一个静态库（target 名 = 文件名），构造函数只收 `config_path`；耦合只经共享类型头（`Frame` / `Armor` / `Target` / `Command` / `angle` / `viz`）；解算失败沿 `Armor::solved` 传递，丢失超时返回 `nullopt`；相机 SDK 头只在 `camera.cpp` / `camera2.cpp` 包含（头里前置声明）；只有 `apps/auto_aim` 与 `auto_aim_test` 调 `Gimbal::send`
- **配置与算法**：`configs/auto_aim.yaml` 是可调参数唯一数据源（曝光、检测、内参、手眼、跟踪、瞄准、串口），缺项或类型错误直接抛异常；固定几何（4 块板、90° 间距）写在 `Target::armor_count`；`DetectorParams` 定义一次，生产链路与 `detector_tuning` 共用；检测四步公开只为调参；`center_of`、角度换算、`plate_spacing` 等重复实现收口到共享头
- **跟踪**：10 维 EKF `[cx cy cz vx vy vz ax az θ ω]`，x/z 白噪声加加速度、y 白噪声加速度、θ 白噪声角加速度，观测 `[xyz, yaw]`；圆半径 `armor_radius=200mm` 走配置，板数固定 4 块（90° 均布，`Target::armor_count` 写死）；关联先过环形门限 `armor_radius_tolerance=150mm` 再取最近邻；换板用 `remainder` 对齐 θ、转速不变；丢失靠预测撑 `track_max_lost_ms=120`，超时重起步；预瞄沿圆周走 `target.armor(t, plate)`
- **瞄准**：两段式预瞄给初值，重力 $\frac{1}{2}gt^2$ 抬高瞄准点后按抬高后的弹道距离迭代 `flight` 至自洽（等价于倾斜弹道用仰角算水平速度），预瞄时刻取 `flight + latency_ms`（曝光中点到云台到位含处理、串口、云台响应）；选板在弹着时刻做（板面法线 · 板指向相机最大，最差入射 46.7°，无需滞回）；`air_drag_k` 非 0 时用 $t=(e^{kd}-1)/(kv_0)$；`yaw_vel` / `pitch_vel` 与 `yaw_acc` / `pitch_acc` 对预瞄模型 5ms 中心差分（不用帧间差分，换板会出假尖峰）
- **开火门**：在 `Aimer::aim` 里，`distance·tan(err)`（`atan2(|cross|, dot)`）连续 < `fire_miss_mm=60`、距离 500~7000mm、够 `fire_delay_ms=50` 才置 `shoot`；条件破了或丢目标立刻清零计时；换板 3.33° 跳变会自动关门；无目标先原位停留 `lost_hold_ms` 再按 `return_deg_per_s` 归零，两轴归零后 `mode=0` 交还电控
- **通信**：收发定长帧 28/29 字节、帧头 `'DX'`、小端、CRC16（0x8408 / 0xFFFF）；非阻塞读写，`com_port` 留空即离线模式；详见 3.8
- **可观测性**：八个测试工具按流水线切分；`solver_test` / `tracker_test` / `auto_aim_test` 看估计量，`camera_test` / `camera2_test` / `detector_test` / `detector2_test` 看原始结果，`aimer_test` 看开火门；配色统一收在 `viz.hpp`（只服务 `test/`），`calibration/` 就地画提示；PlotJuggler 键表见 3.9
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

- **检测参数**：`detector_tuning` 实时调 `classic` 全部参数（左图叠加灯条与配对，右图闭运算二值图），ESC 打印可粘贴的 YAML；`model` 只有 `score_threshold`
- **相机内参**：`capture` 摆 15~20 个姿势（画面四角/中心、远近、两轴倾斜 20~40°；角点识别到才允许存图）→ `camera_calib` 逐张打印重投影误差并输出 `camera_matrix` / `distort_coeffs`；棋盘格几何在 `configs/calibration.yaml`（`pattern_cols` / `pattern_rows` 是内角点数，`square_mm` 边长），平均重投影 <0.5px 可用。改了 `image_flip` 必须重标或手工镜像（$c_x\to W-1-c_x$、$c_y\to H-1-c_y$、$p_1,p_2$ 取反，$k_1,k_2,k_3$ 不变）
- **手眼**：棋盘格与底盘固定、`com_port` 指向电控（工具只读串口）；`handeye_calib` 按 `s` 采 8~15 组（yaw/pitch 各动 ≥5°、棋盘格完整在画面内）、`d` 撤销、`q` 解算；判据 roll 分离度 <0.05、重投影 <1px；粘贴后跑 `solver_test` / `tracker_test`。`pitch_axis_offset_mm` 只有 z 分量，x/y 是规范自由度（工具固定 0）
- **弹道阻力**：静止靶 3~7m 各 10 发取**纵向**中位数（横向受 yaw 与风影响），距离误差 <5cm，先填实测 `bullet_speed`；`drag_fit configs/auto_aim.yaml 5,18 7,52` 反解 $k$ 与逐组残差，RMS >10mm 判不是纯二次阻力；一维解析式比二维保守约 35%，得到的是有效系数（不是 $C_d$），填入 `air_drag_k` 即可

### 3.8 下位机通信

`Gimbal` 独占串口（默认 `/dev/ttyACM0`，115200 8N1），双向定长帧，小端、无填充、帧头 `'DX'`：

| 方向 | 长度 | 内容 |
|---|---|---|
| 电控 → 视觉 | 28B | 相机光轴世界 yaw/pitch 及角速度、弹速、id |
| 视觉 → 电控 | 29B | mode（0 不控制 / 1 控制不开火 / 2 控制并开火）、目标绝对 yaw/pitch 及一二阶导 |

- CRC16 查表右移、反射多项式 `0x8408`、初值 `0xFFFF`、无最终异或（`"123456789"` → `0x6F91`）
- 读非阻塞排空取最新帧；写非阻塞，电控收不下就丢，靠帧头 + CRC 重对齐；析构前 `tcdrain` 保证最后的 mode 0 发出
- 带宽 200Hz × 28B = 5.6kB/s（115200 单向上限 11.5kB/s），物理上限约 410Hz
- 收发两向 yaw 都是相机光轴世界航向，大小 yaw 由电控合成；视觉内部 yaw 向右为正、电控帧里向右为负，`Gimbal::read` / `send` 对 yaw / yaw_vel / yaw_acc 统一取反；`pitch` 向上为正直传
- 前馈四项（`yaw_vel` / `pitch_vel` / `yaw_acc` / `pitch_acc`）由 `Aimer` 算出，丢失目标时全部清零；`com_port` 留空即离线模式（read 不更新姿态、send 丢弃）

### 3.9 实时曲线

`auto_aim_test` 用 UDP JSON 把全链路量推到 PlotJuggler（`Streaming → UDP Server`，端口 `9870`，格式 JSON），并且和 `apps/auto_aim` 一样下发指令；只看曲线就把 `com_port` 留空跑离线模式。键名按前缀分组：

| 前缀 | 键 |
|---|---|
| `loop/` | `fps` |
| `detector/` `solver/` | `armors` / `solved` |
| `target/` | `x` `y` `z` `dist` `yaw_deg` `pitch_deg`（本帧观测） |
| `predict/` | `dist` `theta_deg` `omega_deg` `ax` `az` |
| `tx/` | `mode` `shoot` `is_empty` `yaw_deg` `pitch_deg` `dist` `yaw_vel_deg` `pitch_vel_deg` `yaw_acc_deg` `pitch_acc_deg` |
| `gimbal/` | `yaw_deg` `pitch_deg` `yaw_vel_deg` `pitch_vel_deg` `bullet_speed` |
| `err/` | `yaw_deg` `pitch_deg`（`tx` 减 `gimbal`） |
| `fire/` | `miss_mm` `miss_med_mm` `miss_max_mm` `err_deg` `aim_ms` `shoot`（`miss_med_mm` / `miss_max_mm` 只有 `aimer_test` 推） |

推出去的所有角量都折成度；没有解算结果时目标相关字段填 0，用 `solver/solved` 判断该段是否有效。

### 3.10 配置

`configs/auto_aim.yaml` 是唯一一份相机参数，也是总配置；`configs/calibration.yaml` 只放棋盘格几何。相机 2（D435）段只有 `d435_exposure_ms`（0 自动 / >0 手动 ms）。检测段 `detector` 选前后端，`model_path` 指引擎、`score_threshold` 是置信度下限；`detector: classic` 时灯条参数生效。

## 4 未来优化方向

- 现场标定：`latency_ms`（当前 12.0 是估值）、`fire_miss_mm` / `fire_delay_ms`、`track_measure_noise` / `track_yaw_noise`、`air_drag_k`（当前 0）
- 整机建模：当前四块装甲板按同一水平面（同一半径、同一高度，90° 等角分布）建模；未考虑整机几何与高低板，后续需按整机模型适配不同高度/半径的装甲板
- 自启动：还没有自启脚本与 `.desktop` 配置（可参考 sp_vision_25 的 `autostart.sh` + `screen` 方案）
- 核实 `image_flip: 180` 与 `camera_matrix` 是否匹配
- `Yolo` 的置信度与 `Armor::alive` 暂无消费者；模型路径没有重投影门
- 全工程 `clang-format -i` 未做

