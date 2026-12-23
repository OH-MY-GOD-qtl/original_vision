# 鼎行·双创战队 自瞄

面向 RoboMaster 3V3 哨兵。海康前视负责检测、解算、跟踪和瞄准，D435 后视用于双相机转向逻辑验证。

**上机前先确认串口行为。** 接入电控后，`auto_aim` 和 `auto_aim_test` 都可能下发开火指令。只看画面时，优先使用支持 `--offline` 的工具。

## 编译与部署

在仓库根目录执行。需要 C++17、CMake ≥ 3.16、OpenCV 4、Eigen3 和 yaml-cpp。当前 [CMake](CMakeLists.txt) 始终构建 YOLO 模块，即使使用传统检测也需要 CUDA 和 TensorRT 开发库（`/usr/local/cuda`、`libcudart`、`libnvinfer`）。

```bash
sudo apt install -y git g++ cmake libopencv-dev libeigen3-dev libyaml-cpp-dev
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j 4
```

<details>
<summary>开发机与 Jetson 部署、设备权限、TensorRT 引擎</summary>

- 开发机为 Windows + WSL（CUDA 13.3、TensorRT 11.2.1），部署机为 Jetson Orin（JetPack、CUDA 12.6、TensorRT 10.3）。
- [相机 SDK](third_party/camera_sdk/) 已包含海康 MVS 和 RealSense 的 amd64、arm64 版本。非 root 使用 D435 时将 `third_party/camera_sdk/realsense/udev/*.rules` 安装到 `/etc/udev/rules.d/`，重新加载规则并重插设备。

当前默认使用 `detector: model`，运行检测前需要生成引擎。在目标机生成，换 GPU 架构、CUDA 或 TensorRT 版本后重建。Orin 上将 `trtexec` 换成 `/usr/src/tensorrt/bin/trtexec`。

```bash
trtexec --onnx=assets/yolo/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx \
  --saveEngine=assets/yolo/Infantry-v8n-fp16-20260726.engine
```

</details>

### 绑定电控串口

电控当前对应 `/dev/ttyACM0`。用 udev 按设备 ID 创建固定链接 `/dev/gimbal`，重启或重新插拔后，即使串口编号变化，程序仍可通过该链接访问电控。使用 `--offline` 时可跳过此节。

1. 将当前用户加入 `dialout` 组，注销并重新登录后生效。

   ```bash
   sudo usermod -aG dialout "$USER"
   ```

2. 读取电控的 USB 设备 ID。取输出中属于电控的同一组 `idVendor`、`idProduct` 和 `serial`，避免误用 USB 集线器的属性。

   ```bash
   udevadm info -a -n /dev/ttyACM0 | grep -E 'ATTRS[{](idVendor|idProduct|serial)[}]'
   ```

3. 执行 `sudoedit /etc/udev/rules.d/99-usb-serial.rules`，将下面的三个示例值替换为实测值，整条规则写在一行。

   ```udev
   SUBSYSTEM=="tty", ATTRS{idVendor}=="1234", ATTRS{idProduct}=="5678", ATTRS{serial}=="A1234567", SYMLINK+="gimbal"
   ```

4. 重新加载规则，触发电控串口的设备事件。

   ```bash
   sudo udevadm control --reload-rules
   sudo udevadm trigger --settle --subsystem-match=tty --sysname-match=ttyACM0
   ```

5. 检查链接和读写权限。

   ```bash
   ls -l /dev/gimbal  # 预期指向 ttyACM0
   test -r /dev/gimbal && test -w /dev/gimbal && echo "串口可读写"
   ```

6. 确认绑定成功后，将 [configs/auto_aim.yaml](configs/auto_aim.yaml) 中原有的 `com_port: "/dev/ttyACM0"` 改为 `com_port: "/dev/gimbal"`。

## 启动命令

从仓库根目录按需单独运行。上机前核对 [总配置](configs/auto_aim.yaml) 的 `enemy_color`、`detector`、`image_flip`、内参和 `com_port`。同一台相机不能同时被多个程序占用。

### 标定（calibration）

源码按职责分为 [相机与手眼](calibration/camera/)、[检测调优](calibration/detector/) 和 [跟踪噪声](calibration/tracker/)。所有工具统一输出到 `build/calibration/`。

```bash
./build/calibration/capture configs/auto_aim.yaml configs/calibration.yaml assets/calib  # 采集棋盘图
./build/calibration/camera_calib configs/calibration.yaml assets/calib                    # 计算内参
./build/calibration/handeye_calib configs/auto_aim.yaml configs/calibration.yaml         # 手眼标定，只读串口
./build/calibration/burst_capture configs/auto_aim.yaml      # 定时连拍
./build/calibration/timestamp_check configs/auto_aim.yaml    # 检查时钟漂移
./build/calibration/detector_tuning configs/auto_aim.yaml    # 调整传统检测参数
./build/calibration/thread_scan configs/auto_aim.yaml        # 比较 OpenCV 线程数
./build/calibration/measurement_noise configs/auto_aim.yaml recording.avi  # 换成实测录像路径
```

`burst_capture` 在预览时按 `q` 退出，按 `s` 开始连拍。开始后自动拍完 300 张，写入仓库的 `calibration/img/`。每次从 `1.jpg` 开始编号，**会覆盖同名照片**，请先移走需要保留的照片。

`capture` 和 `handeye_calib` 默认搜索全图。背景杂乱时，按住鼠标左键拖框，圈住完整棋盘并保留四周白边。黄框固定在图像上，移动棋盘后可重新框选，右键恢复全图。拖框期间仍持续取图，松开鼠标后才接受采样。

预览在半分辨率图上异步运行 SB 检测，丢弃已满 200 ms 的提示。正式采样和离线标定使用全分辨率 SB 高精度模式，失败后再做穷举搜索。框选只限定搜索区域，角点坐标始终相对于完整原图。

`capture` 保存完整 JPG，框选时另存同名的 `.jpg.roi` 文件（原图像素 x、y、宽、高）。范围写入失败时撤销本次保存。移动或删除照片时请一并处理。`camera_calib` 自动读取范围，旧图没有该文件时搜索全图，范围无效时跳过该图。

棋盘静止后按 `s`，即使显示 `search` 也可尝试。程序会在后台复核按键时的原图，`checking` 期间不接受下一次保存。看到 `saved` 后再拍下一张，`not saved` 表示本次未保存。按 `q` 退出会等待当前任务完成。已有编号会跳过，不同标定批次请使用不同目录。

`handeye_calib` 共用上述异步预览。按 `s` 后，后台用原图检测亚像素角点并解算位姿，姿态取同一帧曝光中点的串口记录。`no pose` 表示还没有姿态记录，`duplicate` 表示姿态重复。`checking` 时暂不接受 `s` 和 `d`，按 `q` 会等本次采样完成再解算。以 `shots` 计数增加为采样成功的标志。

### 测试（test）

#### 离线回归

编译时启用 `BUILD_TESTING=ON`。下列 15 项由 CTest 运行，按需传入配置路径，无需相机、电控串口或推理引擎。单独运行时，把示例中的 `tracker_models` 换成表中任一 CTest 名称。

```bash
(cd build && ctest --output-on-failure)       # 全部 15 项回归
(cd build && ctest -V -R '^tracker_models$')  # 四种平移策略和四种自转设置
```

| CTest 名称 | 测试文件 | 验证内容 |
|---|---|---|
| `tools` | [tools_test.cpp](test/tools/tools_test.cpp) | 单调时钟单位、帧率、分位数边界和采样顺序 |
| `chessboard` | [chessboard_test.cpp](test/calibration/chessboard_test.cpp) | 固定 11×8 内角点的暗光棋盘、框选范围读写、预览与采样的原图坐标 |
| `geometry` | [geometry_test.cpp](test/geometry/geometry_test.cpp) | 两轴与相机外参变换、灯条精修、六自由度位姿、异常观测、协方差与带噪跟踪 |
| `yaw_frame` | [yaw_frame_test.cpp](test/geometry/yaw_frame_test.cpp) | 双 yaw 坐标变换、相对角速度及大 yaw 接管时的保持与回摆。两轴同轴和接管条件均为仿真假设 |
| `barrel` | [barrel_test.cpp](test/geometry/barrel_test.cpp) | 零偏差、仅安装角、仅偏心及两者组合的正反变换，检查无效解与配置维度 |
| `tracker_regression` | [tracker_regression_test.cpp](test/tracker/tracker_regression_test.cpp) | 世界系观测关联、换板、丢失重建、重新确认与连续对准计时 |
| `estimation` | [estimation_test.cpp](test/estimation/estimation_test.cpp) | Adaptive 对固定 CA 自转的隔离、双分支与 follow 一致性、IMM 分支交互、概率更新、跨界相位、重置和失败校正回滚 |
| `prediction` | [prediction_test.cpp](test/motion/prediction_test.cpp) | 验证 CV、CA 分步传播、混合模型交叉协方差、Singer 长步长方差与非法参数拒绝 |
| `motion_benchmark` | [motion_benchmark.cpp](test/motion/motion_benchmark.cpp) | 用 `--check` 校验位姿校正解析解、Singer 分步传播、独立概率与倍率、十组轨迹的协方差分解和统计量 |
| `filter_comparison` | [filter_comparison.cpp](test/motion/filter_comparison.cpp) | 二维小车联合 EKF、换算中心的联合 KF 与独立 KF，校验零偏置等价性与非零偏置相关项 |
| `tracker_motion` | [tracker_motion_test.cpp](test/tracker/tracker_motion_test.cpp) | 使用固定跟踪参数回放启动、运动突变和目标交叉 |
| `tracker_models` | [tracker_motion_test.cpp](test/tracker/tracker_motion_test.cpp) | `--models` 用 yaml-cpp 在内存中克隆配置，验证 16 种组合、周期变速自转与平移、Adaptive 倍率作用范围及配置兼容性 |
| `omni_view` | [omni_view_test.cpp](test/omni/omni_view_test.cpp) | 合成双路图像、帧龄、异步到帧和后视连续确认 |
| `omni_controller` | [omni_controller_test.cpp](test/omni/omni_controller_test.cpp) | 前视抢占、模拟转向回执、冷却和超时故障 |
| `omni_serial` | [omni_serial_test.cpp](test/omni/omni_serial_test.cpp) | 用伪终端模拟电控，检查姿态回传时效和串口只读行为 |

CTest 中的 `tracker_motion`、`tracker_models`、`tracker_regression`、`geometry` 和 `yaw_frame` 共用 [tracker_test.yaml](configs/tracker_test.yaml) 的固定参数。后两项还从 [geometry_test.yaml](configs/geometry_test.yaml) 读取专用场景。实机调参只修改生产配置。

直接运行 `./build/tracker_motion_test configs/auto_aim.yaml` 可回放当前生产参数。追加 `--models` 对照全部组合。两种方式都只读输入文件，测试不会生成 `motion_*.yaml`。周期变速用例叠加匀速平移和 1 Hz 角速度变化，3 s 后恢复匀角速。测试检查圆心和角速度 RMSE、角速度误差峰值及恢复 0.6 s 后的误差峰值。阈值按固定夹具设定。手动换用其他参数时，超限可能来自参数变化。

#### 离线运动模型对比

在仓库根目录运行。每条轨迹 6 秒、50 Hz，使用 12 个固定种子。两项测试均支持 `--per-seed` 逐次输出，也可用 `--check` 运行单种子回归。

```bash
cmake -S . -B build/bench-release -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/bench-release --target motion_benchmark filter_comparison -j4
build/bench-release/motion_benchmark > build/motion.csv
build/bench-release/filter_comparison > build/filter-comparison.csv
```

- [motion_benchmark](test/motion/motion_benchmark.cpp) 直接观测三维中心和朝向。除四种原有策略外，对照高过程噪声 CA、Singer、独立 IMM 概率和独立 Adaptive 倍率。`nees3` 统计三维位置。
- [filter_comparison](test/motion/filter_comparison.cpp) 模拟二维小车中心和前向偏置定位点。用 `joint_center` 和 `independent_kf` 比较相同中心换算下保留或舍弃测量互相关的影响。`nees3` 统计平面位置和朝向。

配对时按场景、偏置（如有）和种子对齐，比较位置与朝向 RMSE。以上实验参数独立于生产配置。需要验证观测关联和换板时运行 `tracker_models`。

#### 上机测试

以下 8 个程序都需要相机。在仓库根目录执行表中命令。后四项通过 [serial_args.hpp](test/gimbal/serial_args.hpp) 解析可选参数 `--offline`，加上它会跳过串口，使用零姿态和配置弹速，无法验证实际对准情况。

| 测试文件 | 运行命令 | 观察内容 | 接通串口并去掉 `--offline` 后 |
|---|---|---|---|
| [camera_test.cpp](test/camera/camera_test.cpp) | `./build/camera_test configs/auto_aim.yaml` | 海康预览 | 不使用串口 |
| [camera2_test.cpp](test/camera/camera2_test.cpp) | `./build/camera2_test configs/auto_aim.yaml` | D435 预览 | 不使用串口 |
| [detector_test.cpp](test/detector/detector_test.cpp) | `./build/detector_test configs/auto_aim.yaml` | 海康检测框与耗时 | 不使用串口 |
| [detector2_test.cpp](test/detector/detector2_test.cpp) | `./build/detector2_test configs/auto_aim.yaml` | D435 检测框与耗时 | 不使用串口 |
| [solver_test.cpp](test/solver/solver_test.cpp) | `./build/solver_test configs/auto_aim.yaml --offline` | 位姿与重投影 | 只读 |
| [tracker_test.cpp](test/tracker/tracker_test.cpp) | `./build/tracker_test configs/auto_aim.yaml --offline` | 跟踪与换板 | 仅跟随 |
| [aimer_test.cpp](test/aimer/aimer_test.cpp) | `./build/aimer_test configs/auto_aim.yaml --offline` | 偏差与开火计时 | 仅跟随 |
| [auto_aim_test.cpp](test/auto_aim/auto_aim_test.cpp) | `./build/auto_aim_test configs/auto_aim.yaml --offline` | 全链路 | **收到首帧姿态后可能开火** |

### 应用（apps）

[双相机观察](apps/omni_aim.cpp) 默认只读串口，可加 `--offline`。去掉 `--manual` 后自动模拟转向回执。

```bash
./build/apps/omni_aim configs/auto_aim.yaml --manual
```

[单相机自瞄](apps/auto_aim.cpp) **会下发控制指令，可能开火**，不支持 `--offline`。确认允许下发后再启动。

```bash
./build/apps/auto_aim configs/auto_aim.yaml
```

## 上机与排查

海康 MV-CS016-10UC 使用 USB 3，D435 使用 640×480 BGR8 彩色流（60 fps）。相机断线重连时读取可能阻塞，窗口无响应可用 Ctrl+C 退出。`com_port` 留空会全局禁用串口，配置了端口却打不开时程序会报错。

### 双相机验证

海康和 D435 独立采集。前视做解算和跟踪，后视只检测。在线回传过期时，前视保留检测框并跳过解算。[观察条件](apps/omni_view.hpp)和[转向状态机](apps/omni_controller.hpp)分别读取 `omni_view`、`omni_control`。

1. 前视有框、仍在跟踪或画面过期时，禁止新建后视任务。前视新鲜、无框且为 `Lost` 后，后视默认连续检出 3 帧才请求转向。
2. 加 `--manual` 后按 `a` 开始，按 `d` 完成。后视丢框不取消任务。等待开始或转向期间，前视单帧检出即抢占，按 `s` 确认停止。
3. 完成或停止后进入冷却，结束后用新帧重新计数。超时或任务中前视断流进入 `FAULT`，前视恢复后需确认停止。按 `q` 或 Esc 退出。

界面中的 180° 仅为计划角度，不能用小 yaw 回零判断转向完成。

### 实时曲线

PlotJuggler 选择 **Streaming → UDP Server**，本机端口 `9870`，格式 JSON。

| 现象 | 优先查看 |
|---|---|
| 有框但无轨迹 | `auto_aim_test` 的 `detector/armors`、`solver/solved`、`assoc/` 和 `quality/observed`。解算成功后仍可能被跟踪器拒绝 |
| 转动时位置漂移 | `gimbal/sample_gap_ms`（−1 表示无记录）、`solver/max_px`、`predict/state`。纯预测期间仍会输出目标 |
| 瞄准条件不稳定 | `aimer_test` 的 `fire/gimbal_err_deg` 表示云台当前与指令前向的夹角，`fire/miss_mm` 表示枪管轴线在瞄准平面上的偏差。连续对准时间和判定结果看 `fire/aim_ms`、`fire/shoot`。实际发送模式看 `tx/mode`，此工具最高为 1 |
| 双路抢占异常 | `omni_aim` 的 `front/pose_valid`、`front/armors`、`rear/hits`、`omni/task_id` 和 `omni/turn_state`（0 空闲、1 请求、2 转向、3 取消、4 异常） |

## 设计要点与工程决策

### 数据流与接口约定

```text
Camera → Frame → Detector → Armor[] → Solver → Tracker → Target → Aimer → Command → Gimbal
```

- **时间**　[Frame](include/frame.hpp) 绑定 BGR 图像与曝光中点。解算按该时刻插值云台姿态，跟踪沿用帧时间，瞄准判断另读最新姿态和弹速。姿态历史使用主机读取回传的时间，串口传输延迟尚未实测。
- **坐标**　[视觉坐标系](include/angle.hpp) 为右手系，x 右、y 下、z 前，yaw 向右为正，pitch 向上为正，内部角度用弧度。局部世界系以小 yaw 零位为基准，随大 yaw 转动。[Target](include/target.hpp) 的 `theta` 是圆心指向 0 号板的水平径向角，`omega` 是它相对局部世界系的变化率。回传 `yaw_vel` 是小 yaw 轴角速度，无法据此单独确定大 yaw 的转动。
- **坐标变换**　相机和枪管共用 [pitch_to_world](include/angle.hpp)，两轴偏移只随小 yaw 旋转。Solver 将固定的相机外参与曝光时刻的云台姿态合成，缓存本帧的相机到世界系变换。Aimer 按当前姿态和指令姿态分别求枪口射线。
- **观测**　[传统检测](src/detector.cpp) 和 [TensorRT 检测](src/yolo.cpp) 都输出从左上起顺时针排列的四角。[解算器](src/solver.cpp) 输出位姿和 `[x,y,z,yaw]` 协方差。解算失败时清空结果，跟踪器跳过 `solved=false` 的板。
- **状态**　连续命中后从 `Detecting` 进入 `Tracking`，短时漏检进入 `TempLost` 并只做预测，超时丢弃旧轨迹。仅在 `Tracking` 且距离和偏差连续达标时允许开火。失去对准或帧间隔超过 `fire_max_frame_gap_ms` 会重置计时。

### 关键算法与难点

**云台转动时，静止目标为何会漂移？** 图像曝光和串口回传不同步。[姿态插值](src/gimbal.cpp) 按曝光中点查找前后样本，pitch 线性插值，yaw 沿最短弧插值，例如从 +179° 到 −179° 只转 2°。查询超出历史范围时只能取端点，排查漂移先看 `gimbal/sample_gap_ms`。

**远处灯条只有几像素宽，端点容易跳动。** `classic` 先按高度差、倾角差和上下错位给候选灯条对打分，再贪心配对。[亚像素精修](src/lightbar_refine.cpp) 在三个截面上插值寻找灰度半高点，用截面中点确定灯条中轴，再沿轴找上下端点。任一灯条精修失败或四角无效，整板回退到原始角点。

**两个姿态的重投影误差接近，如何选解？** 平面 IPPE 给出候选位姿，[Gauss–Newton](src/solver_fit.cpp) 分别优化三维位置和三个姿态角，试探步使误差增大时减半回溯。标称倾角只在拟合后参与评分。首次建轨用单帧首选解，后续保留有效备选解供跟踪器结合历史判断。

**目标旋转时，怎样在换板后保持轨迹连续？** [跟踪器](src/tracker.cpp) 用扩展卡尔曼滤波器（EKF）估计圆心位置、速度、相位、角速度、两组半径和高度差。四块板按 90° 固定编号，对向板等高、等半径。换板时沿用同一条圆心轨迹。只看到一块静止板时，圆心和半径无法唯一确定，估计依赖初值。

[运动预测接口](include/motion/prediction.hpp) 分别接收平移和自转的单轴预测参数。[CV](src/motion/cv.cpp)、[CA](src/motion/ca.cpp) 和 [Singer](src/motion/singer.cpp) 各自计算一步的转移参数和过程噪声。[联合预测](src/motion/prediction.cpp) 将平移参数用于三个空间轴，自转参数用于相位和角速度。两部分步长必须一致。几何量保持恒定，它和运动状态之间的交叉协方差随预测传播。以上实现编译到只依赖 Eigen 的 `motion` 静态库。

[跟踪配置](configs/auto_aim.yaml) 的 `track_motion_model` 选择平移策略，自转用 `track_rotation_model` 单独配置。缺省值为 `follow`。所有组合都保留联合观测更新。

| 自转设置 | 预测行为 |
|---|---|
| `follow` | 沿用原行为，跟随平移分支的 CV 或 CA，Adaptive 的倍率同时作用于平移和自转 |
| `cv` | 固定匀角速度，使用基础角噪声 |
| `ca` | 固定匀角加速度，使用角加加速度谱密度 |
| `imm` | 自转在匀角速度和匀角加速度之间独立切换，可搭配任一平移策略 |

[Tracker](src/tracker.cpp) 负责建轨、关联和输出目标，并为每块板提供[观测方程与校正](src/tracker_observation.cpp)。[MotionFilter](src/estimation/motion_filter.cpp) 管理预测、校正和每帧的自适应倍率。[单轴运动方程](include/motion/model.hpp) 可分别用于平移和自转。联合 IMM 在构造时分配分支和校正临时空间，单分支直接输出该分支的估计。

当前配置对平移、自转均使用 `imm`。联合 IMM 建立 CV/CV、CA/CV、CV/CA、CA/CA 四个分支，斜杠前为平移，斜杠后为自转。仅一侧启用 IMM 时使用两个分支，两侧均固定时使用一个分支。平移 IMM 配合 `follow` 仍使用 CV/CV 和 CA/CA 两个分支。

[联合 IMM](src/estimation/imm.cpp) 按两套转移率分别混合分支。自转的 `track_rotation_cv_to_ca` 和 `track_rotation_ca_to_cv` 单位为 1/s，缺省时分别沿用对应的平移转移率。建轨时使用两侧稳态概率的乘积。每个分支保留完整的状态和交叉协方差，使用相同的板号和观测校正，所有分支成功后才提交。观测可以使两侧的模式概率相关，下一次预测保留这种相关性。

`quality/ca_weight` 和 `quality/angular_ca_weight` 分别表示平移和自转的 CA 边缘概率。固定 CV 或 Adaptive 对应 0，固定 CA 对应 1，`follow` 时两者相等。[Adaptive](src/estimation/adaptive.cpp) 仍依据联合 NIS 调整平移噪声，仅 `follow` 同时调整自转噪声。离线双分支和联合 IMM 共用分支交互、后验概率归一化与状态混合。离线 `motion_benchmark` 的 `split_imm` 直接观测圆心和朝向，分开校正两个滤波器。生产 Tracker 使用装甲板联合观测。Singer 和独立 Adaptive 倍率仍仅用于离线实验。

**同帧出现多块板或重复框，如何关联？** 单目深度误差通常大于横向误差，因此只沿视线按解算方差放宽距离门限。通过门限后，用归一化创新平方（NIS）剔除异常观测，再按 `NIS + log(det(S))` 选最低分，避免高不确定度候选仅因 NIS 偏小而胜出。这里 `S` 是创新协方差。每个框、每个板号每帧最多更新一次。

**枪口位置和方向如何确定？** [枪管几何](include/angle.hpp) 以 pitch 轴参考点为原点。在云台零姿态下，`barrel_offset_mm` 是枪管中心线与 z=0 平面交点的 [x, y]，向右、向下为正。`barrel_angles_deg` 是枪管相对云台前向的 [yaw, pitch]，向右、向上为正。从交点沿中心线量到枪口端面得到 `barrel_length_mm`（当前 180 mm 待实测）。偏心与安装角全为零时枪管中心线穿过 pitch 轴参考点并沿云台前向。

`pitch_axis_offset_mm` 只随小 yaw 转动，枪管随 pitch 和小 yaw 转动。跟踪保留世界坐标。[瞄准器](src/aimer.cpp) 结合重力修正点反求云台关节角和枪口距离 `Command::distance`。显示投影与对准偏差复用同一条枪口射线。无前向解或几何迭代不收敛时不接管云台。

**换板瞬间，如何避免前馈尖峰？** [瞄准器](src/aimer.cpp) 先估算飞行时间，按预计弹着时刻选择正对相机的板，再结合延迟和重力补偿迭代计算瞄准点。直接对相邻帧求差会把换板造成的角度跳变算成角速度。代码固定选中的板号，在预瞄模型上取前后各 5 ms 做中心差分，计算角速度和角加速度。

### 关键取舍

| 问题 | 工程决策 | 原因与代价 |
|---|---|---|
| 相机 SDK 如何隔离 | [海康](src/camera.cpp) 和 [D435](src/camera2.cpp) 各自处理取流、对时与重连，共用 `Frame` 接口 | 两种设备的时间戳语义和故障处理不同。下游只接收图像与曝光中点，无需依赖 SDK |
| 如何避免积压旧帧 | 海康先复制原始图，归还 SDK 缓冲后再转码。D435 队列只留最新一帧 | 海康多一次内存复制，换取更短的缓冲占用时间。D435 处理跟不上时会跳过中间帧 |
| 两路相机如何协作 | [双相机入口](apps/omni_aim.cpp) 为每路分配独立的相机和检测器，[串口接收](apps/omni_serial.hpp) 单独运行 | 一路重连时另一路仍可采集。两路最新画面可能来自不同时刻，因此按各自曝光时间判断是否过期 |
| 后视任务为何只做模拟 | 视觉端生成任务编号，用自动或手动回执验证抢占、取消和超时 | 当前协议缺少大 yaw 的独立反馈和任务回执。模拟能验证状态转换，实际转角与控制权交接仍需联调 |

<details>
<summary>下位机协议与符号转换</summary>

[Gimbal](src/gimbal.cpp) 从 [总配置](configs/auto_aim.yaml) 读取 `com_port` 和 `baud_rate`，默认使用 115200 8N1。设备路径见[绑定电控串口](#绑定电控串口)。定长小端帧，无填充，帧头 `DX`，帧尾 CRC16（反射多项式 `0x8408`，初值 `0xFFFF`，无最终异或）。

| 方向 | 总长 | 载荷顺序 |
|---|---|---|
| 电控 → 视觉 | 28 B | 小 yaw 角、轴角速度、pitch 角、轴角速度、弹速、id |
| 视觉 → 电控 | 29 B | mode、yaw 角/角速度/角加速度、pitch 角/角速度/角加速度 |

`mode` 为 uint8（0 不控制、1 跟随、2 开火），`id` 为 int32，其余载荷为 float32。仅在串口边界对 yaw 及其导数取反，pitch 及其导数直传。`tx/` 记录转换前的视觉值。

</details>

## 标定与配置

生产参数集中在 [auto_aim.yaml](configs/auto_aim.yaml)，缺项或类型错误会报错。棋盘格内角点数和格长见 [calibration.yaml](configs/calibration.yaml)，合成灯条与双 yaw 回放条件见 [geometry_test.yaml](configs/geometry_test.yaml)。

1. **内参**　采集覆盖画面中心、四角、不同距离与倾角的棋盘图。当前 `image_flip: 180` 与内参的匹配仍需核实，改变翻转设置后应按实际输出图像重新标定。
2. **手眼**　接通串口，固定棋盘、底盘和大 yaw。只转小 yaw 和 pitch，两轴采样范围各至少 5°。工具只读串口，按 `s` 采样、`d` 撤销、`q` 解算。[手眼标定](calibration/camera/handeye_calib.cpp) 通过奇异值分解（SVD）对齐多组相对转轴。只转一个轴时，绕该轴的旋转无法确定。roll 分离度 `σ₂/σ₁` 低于 0.05 时补充不同俯仰角的样本。写回参数后，用 `solver_test` 对照近远处板心真值，再接串口检查转动时坐标是否稳定。重投影误差小也可能存在位置偏差。
3. **噪声**　固定相机和静止单板，按距离和侧视角分段录制，每段至少 100 帧有效样本。[measurement_noise](calibration/tracker/measurement_noise.cpp) 估计横向、深度和 yaw 的额外方差，不改写配置。旧配置的 `track_measure_noise` 需拆分为 `track_lateral_noise` 和 `track_depth_noise`。

延迟、角点噪声、解算门限与开火条件仍需实机验证。

### 共用工具

[工具实现](src/tools/) 与 [公开头文件](include/tools/) 按功能分开，调用方按需引用和链接。

| 头文件 | 用途 | CMake 链接目标 |
|---|---|---|
| [tools/plotter.hpp](include/tools/plotter.hpp) | 向本机 PlotJuggler 推送 UDP JSON | `plotter` |
| [tools/viz.hpp](include/tools/viz.hpp) | 绘制四边形、统一配色与跟踪状态标签、判断标记是否可显示 | `viz` |
| [tools/timing.hpp](include/tools/timing.hpp) | 单调时钟的秒与毫秒时间戳、毫秒差和相邻曝光中点的帧率，重复或倒序时帧率记为 0 | 仅头文件 |
| [tools/statistics.hpp](include/tools/statistics.hpp) | `sample_summary` 返回最小值、上中位数和最大值，`percentile` 计算整数百分位数 | `statistics` |

灯条精修、位姿拟合、运动预测分别由 `detector`、`solver`、`motion` 维护。独立标定程序保留在 [calibration/](calibration/)。

## 开发约定

使用 C++17 和项目 [.clang-format](.clang-format)。每个核心模块对应同名静态库。模块间通过 [include/](include/) 中的共享类型和几何函数交互，相机 SDK 头文件仅在 [camera.cpp](src/camera.cpp) 与 [camera2.cpp](src/camera2.cpp) 中引入。

- [Tracker](src/tracker.cpp) 从 `config_path` 读取一次 YAML，将参数传给 `motion` 和 `estimation`。这两个库不读配置文件，独立测试直接传入固定参数。
- [omni_aim](apps/omni_aim.cpp) 等观察程序、测试和标定程序可按需使用共用工具。核心业务模块和生产入口 [auto_aim](apps/auto_aim.cpp) 不依赖绘图和 PlotJuggler 推送。
