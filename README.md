# 鼎行·双创战队 自瞄骨架

机器人视觉自瞄的工程骨架：相机、检测、解算、跟踪、瞄准、开火门、串口收发均已实现。

链路、接口、配置、构建与标定工具都已就位。

代码在两台机器上通用：开发机是 Windows + WSL（CUDA 13 / TensorRT 11），部署机是 Jetson Orin（JetPack，CUDA 12.6 / TensorRT 10.3 / aarch64）。两边只差 `trtexec` 的路径和引擎要各自重建，见「构建」。

## 当前状态

| 模块 | 状态 | 职责 |
|---|---|---|
| `Camera` | ✅ 已实现 | 海康相机取流，输出图像 + 曝光中点时刻 |
| `Detector` | ✅ 已实现 | 图像 → 装甲板像素角点；`model` 走网络、`classic` 走传统色差法 |
| `Yolo` | ✅ 已实现 | 装甲板四关键点网络（TensorRT），一次推理同时给出角点、兵种与颜色 |
| `Solver` | ✅ 已实现 | 像素角点 → 世界系坐标（IPPE PnP + 手眼变换） |
| `Tracker` | ✅ 已实现 | 多帧装甲板 → 唯一目标（10 维卡尔曼：圆心 + 速度 + 水平加速度 + 转角） |
| `Aimer` | ✅ 已实现 | 预瞄点外推 + 重力补偿 + 端到端延迟补偿；开火门：光轴偏差折算成弹着点横向距离，连续达标才置 `shoot` |
| `Gimbal` | ✅ 已实现 | 指令 ↔ 下位机串口（115200 8N1，CRC16） |

## 数据流

```
Camera ──Frame{img, t}──► Detector ──Armor──► Solver ──► Tracker ──Target──► Aimer ──Command──► Gimbal
```

`t` 是**曝光中点**，从相机一路传到跟踪，全链路不使用 `now()`。

`Detector` 按 `detector` 配置把这一帧转发给 `Yolo` 或走传统色差法，出口都是 `std::vector<Armor>`。

云台姿态（相机光轴的世界 yaw/pitch）由 `Gimbal` 从串口回传，不再单独建 `Imu` 模块。

## 依赖

- C++17、CMake ≥ 3.16
- OpenCV 4.x、Eigen3、yaml-cpp
- CUDA 13.x + TensorRT 11.x（模型检测用，要 `libnvinfer` 与 `libcudart`）—— 开发机（Windows + WSL）
- 部署机是 Jetson Orin（JetPack 自带）：CUDA 12.6 + TensorRT 10.3、aarch64，`trtexec` 在 `/usr/src/tensorrt/bin/` 下、不在 `PATH` 里
- 海康 MVS SDK 4.9.0.3（amd64 / arm64 两套已放在 `third_party/`，按机器架构自动选）
- 相机：MV-CS016-10UC（USB3，1440×1080，BayerRG8）

## 构建

```bash
cmake -S . -B build
cmake --build build -j
```

`CMakeLists.txt` 里直接 `find_library(nvinfer / cudart)`、CUDA 头文件按 `/usr/local/cuda` 取，不走 `find_package(CUDAToolkit)`：WSL 的 `PATH` 上有 Windows 版 `nvcc`，那套探测要白跑 10~25 秒。Orin 上 `/usr/local/cuda` 指向 12.6，同一套写法照用、不用改。

TensorRT 引擎与 GPU 架构、CUDA、TensorRT 版本绑定，所以只入库 ONNX，引擎在目标机上生成（已加进 `.gitignore`）。

两台机器各是各自的引擎，在哪台跑就在哪台生成，不能互相拷。

开发机（WSL，TensorRT 11）——`trtexec` 在 `PATH` 上：

```bash
trtexec --onnx=assets/yolo/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx \
  --saveEngine=assets/yolo/Infantry-v8n-fp16-20260726.engine
```

部署机（Jetson Orin，TensorRT 10.3）——`trtexec` 不在 `PATH` 上，必须写全路径：

```bash
/usr/src/tensorrt/bin/trtexec --onnx=assets/yolo/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx \
  --saveEngine=assets/yolo/Infantry-v8n-fp16-20260726.engine
```

嫌长就 `echo 'export PATH=$PATH:/usr/src/tensorrt/bin' >> ~/.bashrc` 后重开终端。

两边都不用加 `--fp16`：TensorRT 11 已经没有这个选项（强类型网络是默认），TensorRT 10 直接按 ONNX 自带的 FP16 权重走。引擎的张量仍是 `images` 1×3×480×640 / `output0` 1×21×6300、类型 fp32。

`trtexec` 最后打印 `&&&& PASSED TensorRT.trtexec` 就是成了，产物是 `assets/yolo/` 下那个 `.engine`（Orin 上 14 MB）。实测 GPU 纯算：开发机 0.49ms，Orin 5.8ms、端到端约 6.1ms（`--iterations` 默认 10 轮预热后）。

## 运行

实车只跑这一个，会下发指令：

```bash
./build/apps/auto_aim configs/auto_aim.yaml # 总链路，下发 mode 0 / 1 / 2
```

`mode` 三个状态的语义见「下位机通信」。

## 测试工具

每个工具把流水线切在第 N 个模块，按 q 退出。除 `auto_aim_test` 外都只读不发指令；
`auto_aim_test` 和 `apps/auto_aim` 一样正常下发 mode 0 / 1 / 2，可以直接拿去跟电控联调：

```bash
./build/camera_test configs/auto_aim.yaml   # 相机取流并显示
./build/detector_test configs/auto_aim.yaml # 检测框叠加到画面，打印 detect 耗时
./build/solver_test configs/auto_aim.yaml   # 距离 / 坐标 / 角度 / 重投影误差 + 噪声统计
./build/tracker_test configs/auto_aim.yaml  # 绿框检测 / 深绿框滤波 / 红框击打位置
./build/auto_aim_test configs/auto_aim.yaml # 全链路画面，推 PlotJuggler，下发指令
./build/aimer_test configs/auto_aim.yaml    # 开火门：miss / aim_ms / shoot 上屏，推 PlotJuggler
./build/calibration/timestamp_check configs/auto_aim.yaml # 时间戳链路自检
```

相机是独占的，同时开两个会崩在 `cvtColor` 的 `!_src.empty()`。

## 标定工具

```bash
./build/calibration/detector_tuning configs/auto_aim.yaml # 传统检测参数（classic），ESC 退出
./build/calibration/thread_scan configs/auto_aim.yaml     # OpenCV 线程数扫描，填回 opencv_threads
./build/calibration/drag_fit configs/auto_aim.yaml 5,18   # 静止靶纵向偏差反解空气阻力系数 k
./build/calibration/capture configs/auto_aim.yaml configs/calibration.yaml assets/calib # 采集标定图
./build/calibration/camera_calib configs/calibration.yaml assets/calib # 算内参，打印可粘贴的 yaml
./build/calibration/handeye_calib configs/auto_aim.yaml configs/calibration.yaml # 手眼：棋盘格 + 转云台
```

操作细节见「检测参数标定」「相机内参标定」「手眼标定」「弹道阻力标定」；`thread_scan`
扫完把最优值填回 `opencv_threads` 即可，没有额外步骤。

## 目录

```
apps/          总链路
assets/        ONNX 模型（引擎按机器生成，不入库）
calibration/   标定工具，一个文件一个标定
configs/       配置，各模块读自己那一段
include/       头文件
src/           实现，与 include 同名
test/          真机测试
third_party/   海康 MVS SDK
```

## 设计要点与工程决策

这一节记录每处“为什么这么写”与各模块的设计要点；操作类说明见后文。

### 简单性：目标 → 架构 → 设计 → 实现

四层逐级收口，像备忘录一样干净。下层不许为了方便去破坏上层。

**目标简单**：只做一件事——哨兵 3V3 命中。

- 不做通用平台，不为「以后可能要用」留接口、留参数、留分支
- 新需求先问：删掉它，命中会变差吗？不会就不做
- 先动参数，再动算法，最后才动结构

**架构简单**：模块数量最少，连成一条直线。

- 流水线单向：取流 → 检测 → 解算 → 跟踪 → 瞄准 → 串口，上游写、下游读
- 模块之间只共享类型头（`Armor` / `Target` / `Command` / `Frame`），不互相 include
- 新功能先想能不能塞进已有模块，塞不进去才新建
- 没有第二个实现就不写抽象：无基类、无回调、无工厂、无插件、无事件总线、无单例、无线程池

**设计简单**：一个量一个来源，一个判定一处。

- 参数只进 YAML（唯一数据源）；判定只留一个函数（`mode_of` / `plate_rotation` / `pi`）；几何只算一次
- 值语义优先：struct 传值，不引入所有权、共享指针、生命周期约定
- 单位只在边界换一次，模块内部只有秒、米、弧度

**实现简单**：读一遍就懂。

- 一个函数一条直线：早返回代替嵌套 `if`
- 理想环境不加防御：不查返回码、不 `try`/`catch`、不 clamp、不缓存兜底（相机取帧超时除外，见「相机模块」）
- 注释一行一条贴代码，不留多行注释块，也不写「1. 2. 3.」的分节注释
- 体量有硬上限：单文件 ≤ 250 行、单函数 ≤ 80 行；生产模块现最大 240 / 69，
  `calibration/handeye_calib.cpp` 经用户同意不压文件长度（381 行），函数仍按 80 行拆

**写之前三问**：只改 yaml 能解决吗？能塞进已有模块吗？删掉这段，命中会变差吗？——三个都答「不能 / 不会」，就别写。

### 时间基准：全链路只用一条时间轴

- `Frame` 把图像与**曝光中点**绑在一起，`t` 从相机一路传到 `Tracker::track` 与 `Aimer::aim`，全链路不调用 `now()`
- 用**设备时钟**而不是主机时刻：设备戳单位 10ns、标记曝光开始，帧间隔恒定 6.047ms（165.37fps），不受主机调度影响
- 对时只在构造时做一次：预热 100 帧，取“到手时刻 − 设备时刻”最小的一帧当基准；首帧带着流建立开销，拿它对时会让之后每帧稳定偏晚数百微秒
- 时间戳 = `host_epoch + 设备时刻 + 曝光时长 / 2`，设备时钟零点到主机时刻的映射只维护这一处
- 不标定传输延迟：它和曝光时长共用一个观测量（帧到手时刻），拆不开；而 `frame.timestamp` 只参与帧间求差，常数偏移自动抵消
- `timestamp_check` 自检帧间隔、到手延迟与时钟漂移

### 坐标与角度：定义一次，与姿态模型精确互逆

- 云台系与相机系同构：$x$ 右、$y$ 下、$z$ 前；机械对准时手眼矩阵就是单位阵
- `yaw = atan2(x, z)` 正为向右；`pitch = -asin(y / ‖p‖)` 正为向上，也就是云台仰角
- 姿态按 $R_y(\text{yaw})\,R_x(\text{pitch})$ 构造，前进轴是 $(\sin\psi\cos\theta,\ -\sin\theta,\ \cos\psi\cos\theta)$；`pitch` 与这个模型精确互逆，用 `atan2(-y, z)` 会在 yaw 变大时偏大（6m 处 yaw 45°、仰角 10° 差 420mm）
- `direction_of` / `angles_of` 是唯一的换算入口，往返残差在浮点精度内；`plate_rotation` 是「法线朝向 → 板面旋转」的唯一入口（模型 +z 指向板内，所以多转 π），`Solver::project` 与 `Target::armor_rotation` 都调它；Aimer、绘图、测试工具不再各写一份三角函数
- 解算结果直接存**世界系**（$p_{cam} \to p_{pitch} \to p_{world}$），云台转动时静止目标坐标不变，跟踪器不会把云台转动误当成目标运动
- `Armor::yaw` 是板面法线的世界系偏航角，指向相机那一侧，也就是装甲板在圆上的方位
- 目标在图像中心偏右对应 yaw 正，偏下对应 pitch 负

### 检测：网络与色差法二选一，下游不感知

- `configs/auto_aim.yaml` 的 `detector` 决定走哪条：`model` 进 `Yolo`，`classic` 进下面的色差法。两条都只输出 `std::vector<Armor>`，`Solver` 及其之后不用改一行
- 网络一次推理同时给出四角点、9 类兵种和 4 种颜色，省掉「目标检测 + 数字分类」两段；白色装甲板、前哨站只有网络能给
- 网络给的点序是左上、左下、右下、右上，填 `Armor::corners` 要换成 `{0, 3, 2, 1}`。这个换错不报错、只会让 PnP 稳定解错，用 `solver_test` 的洋红线确认一次即可
- 预处理只跑一趟：等比缩放到 480×640（1440×1080 正好整除，不需要填充），拆通道后直接写进**页锁定**的 NCHW float 缓冲，BGR→RGB 与 `/255` 在 `convertTo` 里一起做，拷完即复用、不额外分配
- 后处理按 `21×6300` 的通道优先布局解：类别在 4~12 取最大、颜色在 0~3 取最大，紫色与己方颜色直接丢，角点用 `pad/scale` 还原到原图，再走 IoU 0.2 的 NMS
- 角点落地前过两道几何关：**落在原图外**、**四点不构成凸四边形**（面积 < 1 px² 或内角叉积与绕向反号）。自交或共线的四点交给 PnP 会解出一个数值上成功、物理上荒谬的位姿，这类误检传统法靠 11 项几何先验挡，模型路径只能自己挡。真板的正视与斜视投影都通过，只挡退化四边形
- 引擎输出的特征数不是 21 时**构造阶段就抛异常**：布局与 `decode` 绑定，换模型必须同步改，静默解错比启动失败危险得多
- 不做白板历史过滤：`color_id == 2`（白）直接返回。上游要求「近 5 帧同位置出现过同类别敌方颜色、IoU > 0.3」才认白板，会把前哨站、基地这类白色装甲板静默吞掉
- 1440×1080 实测（开发机 WSL）：GPU 纯算 0.49ms，`detect()` 端到端 3.3ms；同一帧与传统法比角点差 5px 内，与上游部署库逐帧对照（2800 帧、1047 个目标）角点偏差 0.0000px
- 同一份 ONNX 在 Orin 上重建后，GPU 纯算 5.8ms（`trtexec` 实测，端到端约 6.1ms）；Orin 是 Jetson 共享内存架构，比独显慢属正常，帧预算仍是 6.047ms 一帧（165fps），够用
- 引擎与 GPU 架构、CUDA、TensorRT 版本绑定，换机器或升级都用 `trtexec` 重新生成，命令见上一节

以下为 `classic` 的流程：

- 敌方通道减对方通道过 `color_threshold`，再过灰度 `brightness_threshold`，两图取与得到灯条像素
- 按 `morph_size` 做一次闭运算，把点阵屏灯条的断点连成一片；闭运算不撑大外框，膨胀会把灯条两端各撑开半核，越远误差占比越大
- 轮廓取最小外接旋转矩形，先用 `min_lightbar_area` 滤碎点，再用 `min_lightbar_ratio` 滤不够细长的
- 配对过四关：高度相近（`min_height_ratio`）、倾角一致（`max_tilt_diff_deg`）、中心对齐（`max_center_offset`）、间距落在 `min_armor_ratio` ~ `max_armor_ratio` 之间
- 过筛之后**按一致性贪心认领**，一根灯条只属于一块板：候选按「高度差 + 倾角差 + 上下错位」三项归一化得分排序，从最齐的开始配，灯条已被占用的候选直接跳过。四块板 8 根灯条时，全枚举会给出 28 个候选且一根灯条被多块板共用，贪心后只剩 4 块干净的
- 得分里**不含 `gap / h`**：板面偏转时间距会被压短而灯条长度基本不变，这个比值随视角合法变化，拿来打分反而排挤偏转的板，它继续只当筛子用
- 每帧的中间图都是 `Detector` 的成员，复用同一块内存：三通道、差图、两个阈值结果、灰度、掩膜、闭运算结果，一共 9 张 1.5MB 的图。每帧新建一次会让 `lightbar_mask` 从 1ms 涨到 5~6ms —— 32 核上 9 次 mmap/munmap 的建页表和 TLB 冲刷比运算本身贵得多
- 对外三步返回副本，内部 `mask_into` / `close_into` 返回缓冲引用，`detect()` 走内部版，全程零复制。必须分成两套是因为 `cv::Mat::create()` 只要尺寸和类型匹配就原地写、不看引用计数，直接把内部缓冲交出去会让调用方跨帧留着的图被静默改写
- 四步拆开暴露给调参工具，生产链路仍是一句 `detect()`；参数由 `DetectorParams` 定义一次

### 解算：IPPE + 手眼，输出世界系

- 模型点取灯条中轴线四端点，顺序左上→右上→右下→左下，板面按 `armor_tilt_deg` 绕自身宽度轴倾斜（本机 112°，即相对竖直后仰 22°），用 `SOLVEPNP_IPPE` 解位姿
- PnP 对模型的刚性旋转不变，倾角只决定画面上框的形状，位置解与板面方位角都不受影响
- 相机系 → 俯仰系走手眼 $R,t$；相机装在俯仰臂上，所以平移向量随俯仰转动
- 俯仰系 → 世界系走 $R_y(\text{yaw})\,R_x(\text{pitch})$，静止目标的世界坐标不随云台转动变化
- 两轴异面时在 $R_x$ 之后加 `pitch_axis_offset_mm`（不随 pitch 转）；全 0 即按两轴相交处理
- 板面朝向取 PnP 旋转矩阵第三列再取负（模型 $+z$ 指向板内），转到世界系后取偏航角，正好是装甲板在圆上的方位
- `project()` 是 `solve()` 的逆变换（世界系 → 俯仰系 → 相机系 → 像素），只给可视化用，不作为精度依据。两个重载：给 `yaw`，或给完整的模型系 → 世界系旋转；后者用于把观测到的 roll 与额外 pitch 一起画出来
- `solver_test` 终端逐帧打印每块板的距离、世界坐标、yaw / pitch / board 与**重投影误差**：把解算结果用 `project()` 投回像素，与检测角点的最大偏差。**小于 1px 说明角点与模型都干净，大于 3px 说明角点不准或根本不是装甲板**；它不参与任何判定，只供观察
- `solver_test` 还把静止目标的距离与 yaw 攒成 100 帧一批，打印均值 ± 标准差 —— 这两个 sigma 就是 `track_measure_noise` / `track_yaw_noise` 该配的值（量的时候板子必须固定不动）
- `Armor::yaw` 只由 PnP 旋转的第三列（模型 +z 的像）取负、转到世界系后取 `atan2` 得到；roll 与额外 pitch 全链路不用，也不进滤波
- 解算失败不抛异常，`Armor::solved` 保持 `false`，下游跳过

### 模块边界：共享类型头是唯一耦合面

- 构造函数只收 `config_path`，模块自己读配置
- 一个模块一个静态库，**target 名 = 文件名**
- 模块之间不互相 include，只依赖共享类型头：
  - `camera.hpp` 的 `Frame` —— Camera 产、全链路消费
  - `armor.hpp` —— Detector 产、Solver 补齐
  - `target.hpp` —— Tracker 产、Aimer 消费
  - `command.hpp` —— Aimer 产、Gimbal 消费
  - `angle.hpp` —— 角度约定 `direction_of` / `angles_of`，全项目共用
  - `viz.hpp` —— 画面配色与 `draw_quad`，只给 `test/` 用
- 图像与时间戳用 `Frame` 强绑定，不会配错
- 错误沿数据流走，不靠返回值：解算失败 `Armor::solved` 保持 `false`，连续丢失超过 `track_max_lost_ms` 才返回 `nullopt`
- 相机 SDK 的头只在 `camera.cpp` 里包含（句柄用 `void*`）；调用方只依赖 `include/`，SDK 由 `camera` 目标私有链接
- 只有 `apps/auto_aim` 调 `Gimbal::send`；`test/` 与 `calibration/` 全部只读，调参不会误发指令

### 配置与算法：各只有一份

- `configs/auto_aim.yaml` 是唯一数据源：曝光、检测、内参、手眼、跟踪、瞄准、串口全在里面；模块不保留硬编码默认值，缺项或类型错误直接抛异常
- `configs/calibration.yaml` 只放棋盘格几何（内角点、方格边长），相机参数仍从总配置读
- `DetectorParams` 在 `detector.hpp` 定义一次：生产链路读它，`detector_tuning` 通过 `params()` / `set_params()` 复用同一套算法，不在工具里复制第二份
- 检测四步（`lightbar_mask` / `close` / `find_lightbars` / `pair`）单独暴露，只为让调参工具看中间结果；生产链路仍然是一句 `detect()`
- 标定拆成两步：`capture` 负责摆姿势采集（识别到角点才允许存图），`camera_calib` 负责反复重算，结果打印成可直接粘贴的 YAML
- 重复实现一律收口：四角求中心只有 `center_of` 一份，角度换算与「法线朝向 → 板面旋转」全在 `angle.hpp`（`pi` / `deg2rad` / `rad2deg` / `direction_of` / `angles_of` / `plate_rotation`），重力进 YAML

### 跟踪建模：圆心 + 转角，而不是自由板

- 装甲板固定在底盘四周的圆上，所以跟踪的是圆心与转角；半径取 `armor_radius`，板子尺寸固定所以写死，不参与估计
- 状态 10 维 `[cx cy cz vx vy vz ax az theta omega]`：水平两轴用白噪声加加速度模型，竖直受地面约束不设加速度（否则只是给 pitch 添噪声）；`theta` 是装甲板在圆上的方位，也是板面朝向；观测是装甲板世界坐标（3）+ 板面角度（1），位置对转角有耦合，雅可比里 $\partial h/\partial\theta = r$
- 加速度列在 H 里全零，靠多帧位置的二次曲率间接估计；`track_jerk_noise` 按 $2\sigma_a^2/\tau_c$ 取（$\sigma_a$ 是目标加速度幅度，$\tau_c$ 是机动相关时间）
- 换板不是“丢目标重新跟”：相邻两块夹角 `360 / armor_count`，转角用 `remainder` 折到同一分支，看到另一块时先把转角对齐，位置和角度一起跳，转速不受影响
- 预瞄沿圆周走 `target.armor(flight + latency, plate)`，自转目标的下一个击打点在圆上，而不是直线外推
- 四块板都能取值，所以由 `Aimer` 选定打哪一块（见下面「瞄准」）
- 关联是「环形门限 + 最近邻」：先按 `armor_radius ± armor_radius_tolerance` 筛掉不在本机圆上的板（另一台机器人的板挂在别的圆上），再取离预测点最近的，漏检一帧也不会跳过去

预瞄点的计算就一行：

```cpp
// 圆心 + 速度 * t + 半径 * (sin a, 0, cos a)，a = theta + omega * t + i * 360/armor_count
target.armor(t, i)
```

### 瞄准：沿圆周预瞄，重力补偿在最后

- 飞行时间先按当前位置粗算一轮，再用粗算预瞄点的距离修正一次，避免“越远飞得越久、飞得越久又更远”的循环
- 预瞄时刻是 `flight + latency_ms`：`Frame.t` 是**曝光中点**，从快门到云台真的指过去还有处理、串口、云台响应三段（约 10~15ms），目标在这段时间里又走了一段。只推 `flight` 会系统性落在运动目标的后方，静止靶看不出来
- **选板在弹丸到达那一刻做**：跟踪器锁定的那块板在 `flight + latency` 里可能已经转成侧棱（自转 1 圈/秒转过 83°，一半时间背面朝相机）。所以逐块算“板面法线与板指向相机”的夹角，取最正对的那块；四块板间隔 90°，最差入射 46.7°，已经是理论上限
- 选板只让光轴跳 **3.33°**（四块板在 5m 处只占视场 ±2.3°），不需要滞回
- `latency_ms` 视觉内部测不出来（`timestamp_check` 只量到帧到手，剩下的全在下游），靠打运动靶标定
- 重力下坠 $\frac{1}{2}gt^2$ 从 $y$ 减掉（$y$ 朝下，减 $y$ 即抬高），最后才转成世界系 yaw / pitch
- 飞行时间默认按 $d/v_0$；`air_drag_k` 非 0 时换成二次阻力的 $t = (e^{kd}-1)/(k v_0)$，重力项与预瞄时刻自动跟着变长。阻力造成的偏差是**系统性偏下**，开火门看不见，只能靠靶纸反解，见「弹道阻力标定」
- 前馈 `yaw_vel` / `pitch_vel` 是预瞄点的光轴角速度：对预瞄模型在 `hit` 前后各取 5ms 做中心差分，实测与解析导数差 0.06%
- **不能用帧间差分**：换板时光轴瞬跳 3.33°，6ms 帧间隔会算出 550°/s 的假尖峰；模型差分与帧率无关，也不受换板影响。`yaw_acc` / `pitch_acc` 用同一组采样点做二阶中心差分；轨迹是解析模型、无测量噪声，5ms 步长的截断误差实测 6.6e-7 rad/s²，不需要更宽步长
- 无目标时先原位停留 `lost_hold_ms`，再按 `return_deg_per_s` 缓慢归零；**两轴都回到 0 后 `mode` 发 0，把云台交还电控**；首帧以云台当前姿态为原位，避免上电无目标直接下发 0,0 把云台拽向世界零点
- **开火门在 `Aimer::aim` 里，不在 `solve` 里**：判据是「云台现在指的方向」与「指令要求的方向」的夹角，后者只有 `aim()` 手里有云台实测姿态。偏差折算成弹着平面上的**偏移距离** `distance · tan(err)` 再比阈值 —— 用角度阈值会让同一个数在 3m 和 7m 代表不同的物理量（60mm 在 5m 只张 0.69°）
- `miss` 是各向同性的：板面半宽约 70、后仰 22° 投影后半高约 60，60 的圆正好贴在纵向边缘；整面计命中，所以门限比灯条矩形（半高 27.5）宽得多
- 夹角用 `atan2(|cross|, dot)` 而不是 `acos(dot)`：小角度下 `acos` 的精度会掉到 $\sqrt{\epsilon}$ 级，而开火门正好工作在 0.5° 量级
- 开火要迟钝、停火要立刻：条件破了就把 `on_target_since_` 重置，条件成立够 `fire_delay_ms` 才开火；丢目标那一条分支直接 `shoot = false` 并清零计时，不让上一帧的 mode 2 或旧计时顺带到重新捕获
- **换板瞬间不打是几何决定的，不是额外代码**：`best_plate` 换板时指令跳 3.33°，5m 处等于 291mm，远超 `fire_miss_mm`，门自己关掉，计时也跟着重置

### 通信：定长帧、非阻塞读、离线可跑

- 收发都是定长紧凑结构体（28 / 29 字节）并用 `static_assert` 锁长度；帧头 `'DX'`、小端、CRC16 查表
- 读是非阻塞的：一次排空缓冲区，只保留最新一帧，不拖视觉循环
- `Gimbal` 只管通信，不管弹道；收发的 yaw 都是相机光轴的世界航向，大小 yaw 的分配由电控合成
- `com_port` 留空即离线模式：不打开串口，`read()` 不更新姿态，`send()` 丢弃指令；没接电控也能跑检测、解算、跟踪可视化

### 可观测性：每个模块一个观察窗

- 五个测试工具按“流水线切在第 N 个模块”排列：`camera_test` → `detector_test` → `solver_test` → `tracker_test` → `auto_aim_test`；越靠后包含越多上游模块
- 第六个 `aimer_test` 专看开火门：`miss`（云台当前方向与指令的横向偏差）、`aim_s` 已持续时长、`shoot` 翻转，同时推 `fire/*` 到 PlotJuggler；`fire_miss_mm` 就按近 100 帧的中位数（稳态偏差）与最大值（对准瞬间的抖动）来定
- 六个工具都开窗口，其中三个做估计量的诊断对照：`solver_test` 看解算（板面法线指向相机说明角点定义和顺序都对）、`tracker_test` 看几何估计（圆心、圆周、转速）、`auto_aim_test` 看指令与曲线
- 剩下两个只看上游原始结果：`camera_test` 是取流，`detector_test` 是检测框与 `detect` 耗时
- 测试工具里只有 `auto_aim_test` 会下发指令；它把即将发出的 29 字节帧折算成 `tx/*` 键推给 PlotJuggler，配合 `err/*` 可以直接看“指令减云台”还差多少
- 画面配色统一语义：绿框本帧检测、深绿框滤波位置、红框红点击打位置；辅助图元（板面法线、估计圆周、圆心、上屏文字）与它们并列放在 `viz.hpp`，**`test/` 里不存在任何 `cv::Scalar(...)` 字面量**
- **`calibration/` 不在此列**：标定工具画的是自己的提示（棋盘格、灯条矩形、滑动条预览），配色就地写字面量，不走 `viz.hpp`
- 标定链同样按职责拆分：`timestamp_check` 看时间、`detector_tuning` 调检测、`capture` + `camera_calib` 标内参
- 因为配置与算法只有一份，观察窗里看到的就是总链路里实际跑的东西

### 代码风格与当前边界

- 最直白的直线代码，不为抽象而抽象；理想环境不加防御：SDK 返回码、空指针一律不兜底。唯一的例外是相机取帧超时 —— 1s 拿不到帧说明设备掉了，直接重连
- 单位在边界处转换：配置尽量用工程单位（ms、mm、度、m/s），模块内部统一用秒、米、弧度
- 注释一行一条贴代码，不留多行注释块；超过 100 列的行要收掉
- 已闭环：取流 → 检测 → 解算 → 跟踪 → 弹道 → 开火门 → 串口收发；`yaw_acc` / `pitch_acc` 二阶前馈已接

## 坐标与角度约定

云台系取 $x$ 右、$y$ 下、$z$ 前，与相机系同构，机械对准时手眼矩阵就是单位阵。

- `yaw = atan2(x, z)`，正为向右
- `pitch = -asin(y / ‖p‖)`，正为向上，也就是云台的仰角（不是 `atan2(-y, z)`）
- 装甲板模型点取灯条中轴线四端点，顺序左上→右上→右下→左下，板面按 `armor_tilt_deg` 相对竖直倾斜

`Armor::xyz` 与 `Target` 存**世界系**坐标，云台转动时静止目标的坐标不变。

`Armor::yaw` 是板面法线的世界系偏航角，指向相机那一侧，也就是装甲板在圆上的方位。

## 相机模块

- **像素格式**：显式固定 `BayerRG8`，转码用 `COLOR_BayerRG2RGB`（本机相位与 OpenCV 命名相反，用 `BayerRG2BGR` 会红蓝互换）
- **倒装**：`image_flip: 180` 时取流后把图转 180°，下游（检测、解算、手眼）一律按正装处理，代价约 1ms/帧；翻转只能做在转码之后，翻 `bayer_` 会让 RGGB 相位变 BGGR、红蓝互换
- **断线重连**：`read()` 里 1s 取不到帧就当掉线，`close()` 后每 100ms 重试 `open()`，直到重新枚举到设备；`open()` 会重新下发曝光与增益，并重跑 100 帧预热对时，所以重连后时间戳仍然有效
- **只释放自己**：`close()` 只销毁本实例的句柄，不调 `MV_CC_Finalize()` —— 那是 SDK 全局反初始化，会把同进程其它实例一起拆掉
- **先拷再放**：Bayer→RGB 在 Orin 上 p50 0.6 ms，但长尾到 9~13 ms（内存带宽与调频抖动），占着 SDK 缓冲转码会让相机队列溢出，2900 帧丢 13 帧；改成先 `memcpy` 进 `bayer_`（0.25 ms）、立刻 `FreeImageBuffer`、再转码，同样段丢帧降到 1~2 帧
- 代价：一次偶发的 1s 卡顿也会被当成掉线，重连后要再过 100 帧（约 0.6s）才有图

时间戳链路见「时间基准」。自检跑 `timestamp_check`：帧间隔是否恒为 6.047ms、到手延迟是否稳定、设备时钟相对主机漂多少 ppm。
帧间隔跳到 12.094 / 24.188（帧周期的整数倍）才是真丢帧；只有「到手延迟」在抖说明帧在队列里排队，没丢。

## 检测参数标定

跑 `detector_tuning`：左侧窗口原图叠加绿框灯条与红线配对，右侧窗口是闭运算后的灯条二值图，
滑动条实时调全部检测参数，ESC 退出时打印可直接粘贴回 `auto_aim.yaml` 的配置。

工具调用的就是 `Detector` 本体，判定逻辑见「检测」，两边不会跑偏。

只在 `detector: classic` 下有意义：走网络时没有可调的几何参数，唯一的旋钮是 `score_threshold`。

## 相机内参标定

采集和计算分成两个工具：采集要举着板子摆姿势，计算会反复跑。

1. 跑 `capture`，实时预览上叠加识别到的角点，**识别到才允许存图**。按 `s` 存一张，按 `q` 退出。
   第一个参数是相机参数（与总链路共用 `auto_aim.yaml`），第二个是棋盘格几何。
   摆 15~20 个姿势：覆盖画面四角与中心、远近各一档、板面绕两个轴各倾斜 20~40 度；
   别让角点贴边，避开反光和过曝。
2. 跑 `camera_calib`，同一个目录，逐张打印重投影误差，最后打印可直接粘进 `auto_aim.yaml` 的
   `camera_matrix` 与 `distort_coeffs`。某张误差明显偏大就删掉重算。

棋盘格几何只放在 `configs/calibration.yaml`：`pattern_cols` / `pattern_rows` 是**内角点**数
（格子数减一），`square_mm` 是方格边长。平均重投影误差 0.5 px 以内可用。

相机倒装（上下反）不用改代码，把 `auto_aim.yaml` 的 `image_flip` 设成 `180`，`Camera` 取流后
会把图转正，检测、解算、手眼全都按正装处理。但 `camera_matrix` 是相对**翻转后的图**算的，改了
`image_flip` 必须重跑上面两步（`capture` 存的也是翻正后的图）；不想重标就手工镜像：
$c_x\to W-1-c_x$、$c_y\to H-1-c_y$、$p_1,p_2$ 取反，$k_1,k_2,k_3$ 不变。

## 手眼标定

相机装在俯仰臂上，手眼就是「相机 → 俯仰系」的旋转与平移；`pitch_axis_offset_mm` 是 yaw 轴到
pitch 轴的公垂线偏置。三者一起用 `handeye_calib` 标：

1. 棋盘格固定不动，底盘也别动（云台的世界 yaw 参考来自底盘/IMU）；`auto_aim.yaml` 的
   `com_port` 必须指向电控。工具只读串口，云台用遥控或调试口摆姿势。
2. 跑 `./build/calibration/handeye_calib configs/auto_aim.yaml configs/calibration.yaml`。
   预览上会叠加识别到的角点；按 `s` 采一组「棋盘格位姿 + 该帧曝光中点的云台姿态」，按 `d`
   撤销上一组，按 `q` 解算。采 8~15 组：yaw 左右摆、pitch 上下摆，**两个轴都要动至少 5°**；
   棋盘格全程完整在画面里，采的时候尽量停稳。同一姿势重复按 `s` 会被拒绝。
3. 终端逐组打印重投影误差，最后打印可直接粘贴的配置。判据：
   - `roll 分离度 < 0.05`：只动了一个轴，roll 解不出来，重采
   - 重投影误差 `< 1px` 干净，`> 3px` 说明角点、姿态或「棋盘格动了」有问题
4. 粘贴后跑 `solver_test` 看洋红线与重投影，再跑 `tracker_test` 看跟踪。

`pitch_axis_offset_mm` 只有一个 z 分量：公垂线同时垂直于 yaw 轴与 pitch 轴。x 的滑动与
`handeye_offset_mm` 的 x 互相抵消；y 的滑动等于把世界高度原点沿 yaw 轴挪一段，棋盘格的世界 y
也同步挪，不影响相机到目标的相对几何。工具固定 x/y = 0（y = 0 即把原点取在 pitch 轴高度），
所以 `handeye_offset_mm` 的 x 与 CAD 直接量到的值可能差一个平移，这是规范选择，不是误差。

## 弹道阻力标定

`Aimer::solve` 默认只补偿重力（$\frac12gt^2$）。23 m/s 的泡沫弹，阻力减速度与 $g$ 同量级
（7~16 m/s²）；二维弹道积分给出的多余下坠是 5 m 处约 18 mm（1/3 板高）、7 m 处约 52 mm
（接近一个板高），而且是系统性的偏下 —— 开火门看不见它（比的是指令与云台方向，弹道误差
已经烘在指令里）。

在静止靶上量出「弹着点比瞄准点低多少」就能反解出阻力系数：

1. 打静止靶，3 / 4 / 5 / 6 / 7 m 各一组，**每组 10 发取中位数**；只记**纵向**，横向受 yaw 偏差与风影响
2. 距离用卷尺，误差 < 5 cm —— 拟合对距离是指数敏感的
3. 打靶前把 `bullet_speed` 改成当前档位的实测弹速（`air_drag_k` 与弹速无关，但反解用的是这个 $v_0$）
4. 跑 `./build/calibration/drag_fit configs/auto_aim.yaml 5,18 7,52`，输出 $k$ 与逐组残差

**残差 RMS > 10 mm 就别信这个 $k$**：要么散布压过了偏差，要么不是纯二次阻力。

一维解析式 $t=(e^{kd}-1)/(kv_0)$ 比二维积分保守：同一个 $k$ 会多算约 35% 的下坠，所以反解出的
$k$ 比"物理阻力系数"小（真值 0.022 的弹丸会拟合到 0.015 上下）。**这是有效系数，不是教科书上的
$C_d$**。好处是 `drag_fit` 与 `Aimer` 用同一个式子，3~7 m 上自洽后残差 < 1 mm，不需要 RK4。

`air_drag_k` 已经接在 `Aimer::solve` 里，默认 `0.0` 与不算阻力时逐位一致；测出来直接改 YAML 就生效，不用动代码。

## 下位机通信

`Gimbal` 独占一个串口（默认 `/dev/ttyACM0`，115200 8N1），双向定长帧，小端，结构体紧凑无填充。

| 方向 | 长度 | 内容 |
|---|---|---|
| 电控 → 视觉 | 28 字节 | 相机光轴的世界 yaw/pitch 及角速度、弹速、id |
| 视觉 → 电控 | 29 字节 | mode（0 不控制 / 1 控制不开火 / 2 控制并开火）、目标绝对 yaw/pitch 及一二阶导 |

- 帧头 `'D' 'X'`，CRC16 覆盖帧头到校验字段之前，小端存放
- CRC16：查表右移、反射多项式 `0x8408`、初值 `0xFFFF`、无最终异或（`"123456789"` → `0x6F91`）
- 读是**非阻塞**的：每次 `read()` 排空缓冲区并保留最新一帧，不拖视觉循环
- 写也是非阻塞的（`O_NONBLOCK`）：电控一时收不下就丢掉这帧，EC 靠帧头 + CRC 重新对齐，
  串口永远不会把视觉循环钉死
- 带宽：电控 200 Hz × 28 B = 5.6 kB/s，115200 单方向上限 11.5 kB/s；物理上限约 410 Hz，
  再往上要把 `baud_rate` 抬到 230400 以上
- 收发两个方向的 `yaw` 都指**相机光轴的世界航向**，大小 yaw 的分配由电控负责；视觉内部 yaw 向右为正、电控帧里向右为负，`Gimbal::read` / `send` 对 yaw（及 yaw_vel / yaw_acc）统一取反
- `pitch` 向上为正，收发直传
- 前馈两项（`yaw_vel` / `pitch_vel`）与二阶导（`yaw_acc` / `pitch_acc`）由 `Aimer` 按预瞄模型算出；目标丢失时四项全部强制清零，否则云台会按旧速度一直漂
- **`com_port` 留空即离线模式**：不打开串口，`read()` 不更新姿态（yaw/pitch 恒为 0）、
  `send()` 直接丢弃指令。没接电控时也能跑 `detector_test` / `solver_test` / `tracker_test`

## 实时曲线

`auto_aim_test` 把整条链路的量用 UDP JSON 推到 PlotJuggler，并且和 `apps/auto_aim` 一样下发指令（先发再画，上屏与推送耗时不进下发延迟）；只想看曲线不想动云台就把 `com_port` 留空跑离线模式。

1. PlotJuggler 里选 **Streaming → UDP Server**，端口填 `9870`，格式选 **JSON**，点开始
2. 另开终端跑 `./build/auto_aim_test configs/auto_aim.yaml`

键名里的 `/` 会被 PlotJuggler 自动分组：

| 键 | 含义 |
|---|---|
| `loop/fps` | 主循环帧率 |
| `detector/armors` | 检测到的装甲板数 |
| `solver/solved` | 是否有解算成功的板（0/1），用它判断目标相关字段该段是否有效 |
| `target/x` `y` `z` `dist` | 本帧观测到的装甲板世界坐标与距离，m |
| `target/yaw_deg` `pitch_deg` | 本帧观测到的方向，度 |
| `predict/dist` | 滤波后的距离，与 `target/dist` 对比可看出滤波效果 |
| `predict/theta_deg` | 装甲板在圆上的方位角，换板时会跳 `360 / armor_count` |
| `predict/omega_deg` | 估计的转速，度/秒 |
| `predict/ax` `az` | 估计的圆心水平加速度，m/s²，调 `track_jerk_noise` 时看它 |
| `tx/mode` | 即将发出的帧里的模式位：0 不控制 / 1 控制不开火 / 2 控制并开火 |
| `tx/shoot` / `tx/is_empty` | 本地标记，**不再进帧**：shoot 来自开火门（经 `mode` 下发），is_empty = 目标丢失 |
| `tx/yaw_deg` `tx/pitch_deg` `tx/dist` | 即将发出的目标绝对角与距离 |
| `tx/yaw_vel_deg` `tx/pitch_vel_deg` | 指令角速度，度/秒 |
| `tx/yaw_acc_deg` `tx/pitch_acc_deg` | 指令角加速度，度/秒² |
| `gimbal/yaw_deg` `pitch_deg` | 云台当前姿态，度 |
| `gimbal/yaw_vel_deg` `pitch_vel_deg` | 云台回传的角速度，度/秒 |
| `err/yaw_deg` `pitch_deg` | 指令减云台，也就是云台还差多少，度 |
| `gimbal/bullet_speed` | 回传弹速 |
| `fire/miss_mm` | 云台当前方向与指令的横向偏差，就是开火门的判据本身，mm |
| `fire/miss_med_mm` `miss_max_mm` | 近 100 帧 miss 的中位数与最大值（只有 `aimer_test` 推） |
| `fire/err_deg` | 同一个偏差折成角度，度 |
| `fire/aim_ms` | 连续对准已持续多久，ms |
| `fire/shoot` | 开火门输出（0/1），经 `mode` 下发 |

串口上下行都是弧度，**推出去的所有角量都折成度**：带 `_deg` 的是度，角速度是度/秒，
角加速度是度/秒²。

没有解算结果时，目标相关字段填 0，用 `solver/solved` 判断该段是否有效。
`err/*` 是 `tx` 减 `gimbal`；想看「观测减云台」就拿 `target/*` 减 `gimbal/*`，PlotJuggler 里能直接算。

## 配置

`configs/auto_aim.yaml` 是**唯一一份相机参数**，也是总配置，各模块的参数都在里面；
`configs/calibration.yaml` 只放棋盘格几何，相机参数从总配置读。

检测段的 `detector`（`model` / `classic`）选前后端，`model_path` 指引擎文件、`score_threshold` 是置信度下限；`detector: classic` 时，下面那套灯条参数才生效。

## 待办

按顺序补齐：`latency_ms` 的 12.0 是估值，要打运动靶标定一次；`fire_miss_mm` / `fire_delay_ms` 也一样，先看真机 `err/*` 分布再收。

速度前馈与二阶前馈（`yaw_vel` / `pitch_vel`、`yaw_acc` / `pitch_acc`）已接，剩下的是现场标定。

空气阻力：`air_drag_k` 已接进 `Aimer::solve`（默认 0），用 `drag_fit` 打靶反解后填进去即可。

`Yolo` 回填 `Armor::corners` 与 `Armor::unit`（网络类别序号，0 起）；置信度与 `Armor::alive` 还没有消费者，仍是默认值，要用再加。

