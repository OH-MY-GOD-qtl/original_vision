cmake_minimum_required(VERSION 3.16)
project(hik_view LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

# TensorRT 与 CUDA 直接按库名找，不走 find_package(CUDAToolkit)：WSL 上那套探测要 10~25s
set(CUDA_DIR /usr/local/cuda)
find_library(NVINFER_LIBRARY nvinfer)
find_library(CUDART_LIBRARY cudart HINTS ${CUDA_DIR}/lib64)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  set(SDK_ARCH amd64)
else()
  set(SDK_ARCH arm64)
endif()

set(SDK ${CMAKE_SOURCE_DIR}/third_party/camera_sdk/hikrobot)
set(REALSENSE_SDK ${CMAKE_SOURCE_DIR}/third_party/camera_sdk/realsense)

# 导入 SDK：用绝对路径直接链，-l 依赖的库目录不会从静态库传播出去
add_library(MvCameraControl SHARED IMPORTED)
set_target_properties(MvCameraControl PROPERTIES
  IMPORTED_LOCATION ${SDK}/lib/${SDK_ARCH}/libMvCameraControl.so
  INTERFACE_INCLUDE_DIRECTORIES ${SDK}/include)

# RealSense SDK 同理，按架构选官方 2.59.2 运行库
add_library(realsense2 SHARED IMPORTED)
set_target_properties(realsense2 PROPERTIES
  IMPORTED_LOCATION ${REALSENSE_SDK}/lib/${SDK_ARCH}/librealsense2.so
  INTERFACE_INCLUDE_DIRECTORIES ${REALSENSE_SDK}/include)

# 相机模块：SDK 头与库只出现在它的实现里，调用方只需要 include/
add_library(camera STATIC src/camera.cpp)
target_include_directories(camera PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera PUBLIC ${OpenCV_LIBS} PRIVATE MvCameraControl yaml-cpp)

# D435 彩色相机：RealSense SDK 头与库只出现在它的实现里
add_library(camera2 STATIC src/camera2.cpp)
target_include_directories(camera2 PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera2 PUBLIC ${OpenCV_LIBS} PRIVATE realsense2 yaml-cpp)

# 视觉模块：一个模块一个静态库，target 名与模块名一致
set(MODULES detector solver tracker aimer gimbal)
foreach(module ${MODULES})
  add_library(${module} STATIC src/${module}.cpp)
  target_include_directories(${module} PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${module} PUBLIC ${OpenCV_LIBS} Eigen3::Eigen PRIVATE yaml-cpp)
endforeach()

# 运动预测只依赖 Eigen，预测策略和多模型交互由 estimation 管理。
add_library(motion STATIC src/motion/prediction.cpp src/motion/cv.cpp src/motion/ca.cpp src/motion/singer.cpp)
target_include_directories(motion PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(motion PUBLIC Eigen3::Eigen)

# 估计策略使用运动状态，无需相机、检测器或配置解析。
add_library(estimation STATIC src/estimation/adaptive.cpp src/estimation/imm.cpp
    src/estimation/motion_filter.cpp)
target_link_libraries(estimation PUBLIC motion)
target_link_libraries(tracker PUBLIC estimation)

# 算法实现随所属模块编译，不额外暴露模块间依赖
target_sources(detector PRIVATE src/lightbar_refine.cpp)
target_sources(solver PRIVATE src/solver_fit.cpp)
target_sources(tracker PRIVATE src/tracker_observation.cpp)

# 网络检测：YOLO 一条路，只有 detector 用得到
add_library(yolo STATIC src/yolo.cpp)
target_include_directories(yolo PUBLIC
  ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS} ${CUDA_DIR}/include)
target_link_libraries(yolo PUBLIC ${OpenCV_LIBS} Eigen3::Eigen
  PRIVATE ${NVINFER_LIBRARY} ${CUDART_LIBRARY})
target_link_libraries(detector PRIVATE yolo)

add_subdirectory(src/tools)

add_executable(camera_test test/camera/camera_test.cpp)
target_link_libraries(camera_test PRIVATE camera)
set_target_properties(camera_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(camera2_test test/camera/camera2_test.cpp)
target_link_libraries(camera2_test PRIVATE camera2)
set_target_properties(camera2_test PROPERTIES BUILD_RPATH "${REALSENSE_SDK}/lib/${SDK_ARCH}")

add_executable(detector_test test/detector/detector_test.cpp)
target_link_libraries(detector_test PRIVATE camera detector viz)
set_target_properties(detector_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(detector2_test test/detector/detector2_test.cpp)
target_link_libraries(detector2_test PRIVATE camera2 detector viz)
set_target_properties(detector2_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(solver_test test/solver/solver_test.cpp)
target_link_libraries(solver_test PRIVATE camera detector solver gimbal viz)
set_target_properties(solver_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 真机跟踪可视化
add_executable(tracker_test test/tracker/tracker_test.cpp)
target_link_libraries(tracker_test PRIVATE camera detector solver tracker aimer gimbal viz)
set_target_properties(tracker_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(auto_aim_test test/auto_aim/auto_aim_test.cpp)
target_link_libraries(auto_aim_test PRIVATE camera detector solver tracker aimer gimbal
                                            plotter viz)
set_target_properties(auto_aim_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 开火门真机工具：miss / aim_ms / shoot 上屏，仅下发跟随指令
add_executable(aimer_test test/aimer/aimer_test.cpp)
target_link_libraries(aimer_test PRIVATE camera detector solver tracker aimer gimbal plotter viz statistics)
set_target_properties(aimer_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_subdirectory(calibration)
add_subdirectory(apps)

# 离线回归，不需要相机与串口
include(CTest)
if(BUILD_TESTING)
  add_executable(tools_test test/tools/tools_test.cpp)
  target_link_libraries(tools_test PRIVATE statistics)
  add_test(NAME tools COMMAND tools_test)

  add_executable(chessboard_test test/calibration/chessboard_test.cpp)
  target_include_directories(chessboard_test PRIVATE calibration/camera)
  target_link_libraries(chessboard_test PRIVATE ${OpenCV_LIBS})
  add_test(NAME chessboard COMMAND chessboard_test)

  add_executable(omni_controller_test test/omni/omni_controller_test.cpp)
  target_link_libraries(omni_controller_test PRIVATE tracker yaml-cpp)
  add_test(NAME omni_controller COMMAND omni_controller_test ${CMAKE_SOURCE_DIR}/configs/auto_aim.yaml)

  add_executable(omni_view_test test/omni/omni_view_test.cpp)
  target_link_libraries(omni_view_test PRIVATE detector yaml-cpp)
  add_test(NAME omni_view COMMAND omni_view_test
    ${CMAKE_SOURCE_DIR}/configs/auto_aim.yaml ${CMAKE_SOURCE_DIR}/configs/geometry_test.yaml)

  add_executable(omni_serial_test test/omni/omni_serial_test.cpp)
  target_link_libraries(omni_serial_test PRIVATE gimbal yaml-cpp Threads::Threads)
  add_test(NAME omni_serial COMMAND omni_serial_test ${CMAKE_SOURCE_DIR}/configs/auto_aim.yaml)

  add_executable(barrel_test test/geometry/barrel_test.cpp)
  target_link_libraries(barrel_test PRIVATE aimer yaml-cpp viz)
  add_test(NAME barrel COMMAND barrel_test
    ${CMAKE_SOURCE_DIR}/configs/auto_aim.yaml ${CMAKE_SOURCE_DIR}/configs/geometry_test.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/barrel_test.yaml)

  # 合成跟踪及上下游联调使用固定参数，避免生产调参改变回归基线。
  set(TRACKER_FIXTURE ${CMAKE_SOURCE_DIR}/configs/tracker_test.yaml)
  add_executable(yaw_frame_test test/geometry/yaw_frame_test.cpp)
  target_link_libraries(yaw_frame_test PRIVATE solver tracker aimer yaml-cpp)
  add_test(NAME yaw_frame COMMAND yaw_frame_test
    ${TRACKER_FIXTURE} ${CMAKE_SOURCE_DIR}/configs/geometry_test.yaml)

  add_executable(tracker_regression_test test/tracker/tracker_regression_test.cpp)
  target_link_libraries(tracker_regression_test PRIVATE tracker aimer yaml-cpp)
  add_test(NAME tracker_regression COMMAND tracker_regression_test ${TRACKER_FIXTURE})

  add_executable(estimation_test test/estimation/estimation_test.cpp)
  target_link_libraries(estimation_test PRIVATE estimation)
  add_test(NAME estimation COMMAND estimation_test)

  add_executable(prediction_test test/motion/prediction_test.cpp)
  target_link_libraries(prediction_test PRIVATE motion)
  add_test(NAME prediction COMMAND prediction_test)

  add_executable(motion_benchmark test/motion/motion_benchmark.cpp)
  target_link_libraries(motion_benchmark PRIVATE estimation statistics)
  add_test(NAME motion_benchmark COMMAND motion_benchmark --check)

  add_executable(filter_comparison test/motion/filter_comparison.cpp)
  target_link_libraries(filter_comparison PRIVATE motion)
  add_test(NAME filter_comparison COMMAND filter_comparison --check)

  add_executable(tracker_motion_test test/tracker/tracker_motion_test.cpp)
  target_link_libraries(tracker_motion_test PRIVATE tracker statistics yaml-cpp)
  add_test(NAME tracker_motion COMMAND tracker_motion_test ${TRACKER_FIXTURE})
  add_test(NAME tracker_models COMMAND tracker_motion_test
    ${TRACKER_FIXTURE} --models)

  add_executable(geometry_test test/geometry/geometry_test.cpp)
  target_include_directories(geometry_test PRIVATE calibration/tracker)
  target_link_libraries(geometry_test PRIVATE detector solver tracker yaml-cpp statistics)
  add_test(NAME geometry COMMAND geometry_test
    ${TRACKER_FIXTURE} ${CMAKE_SOURCE_DIR}/configs/geometry_test.yaml)
endif()
