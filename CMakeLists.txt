cmake_minimum_required(VERSION 3.16)
project(hik_view LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
  set(SDK_ARCH amd64)
else()
  set(SDK_ARCH arm64)
endif()

set(SDK ${CMAKE_SOURCE_DIR}/third_party/camera_sdk/hikrobot)

# 导入 SDK：用绝对路径直接链，-l 依赖的库目录不会从静态库传播出去
add_library(MvCameraControl SHARED IMPORTED)
set_target_properties(MvCameraControl PROPERTIES
  IMPORTED_LOCATION ${SDK}/lib/${SDK_ARCH}/libMvCameraControl.so
  INTERFACE_INCLUDE_DIRECTORIES ${SDK}/include)

# 相机模块：SDK 头与库只出现在它的实现里，调用方只需要 include/
add_library(camera STATIC src/camera.cpp)
target_include_directories(camera PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera PUBLIC ${OpenCV_LIBS} PRIVATE MvCameraControl yaml-cpp)

# 视觉模块：一个文件一个模块，target 名与文件名一致
set(MODULES detector solver tracker aimer gimbal)
foreach(module ${MODULES})
  add_library(${module} STATIC src/${module}.cpp)
  target_include_directories(${module} PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${module} PUBLIC ${OpenCV_LIBS} Eigen3::Eigen PRIVATE yaml-cpp)
endforeach()

add_executable(camera_test test/camera_test.cpp)
target_link_libraries(camera_test PRIVATE camera)
set_target_properties(camera_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(detector_test test/detector_test.cpp)
target_link_libraries(detector_test PRIVATE camera detector)
set_target_properties(detector_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(solver_test test/solver_test.cpp)
target_link_libraries(solver_test PRIVATE camera detector solver)
set_target_properties(solver_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 真机跟踪可视化
add_executable(tracker_test test/tracker_test.cpp)
target_link_libraries(tracker_test PRIVATE camera detector solver tracker aimer gimbal)
set_target_properties(tracker_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 板面姿态诊断：完整 PnP 旋转 vs yaw-only 跟踪模型
add_executable(tracker_test_pitch_roll test/tracker_test_pitch_roll.cpp)
target_link_libraries(tracker_test_pitch_roll PRIVATE camera detector solver tracker gimbal)
set_target_properties(tracker_test_pitch_roll PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(auto_aim_test test/auto_aim_test.cpp)
target_link_libraries(auto_aim_test PRIVATE camera detector solver tracker aimer gimbal)
set_target_properties(auto_aim_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 开火门真机工具：miss / on_target / shoot 上屏，只读不发指令
add_executable(aimer_test test/aimer_test.cpp)
target_link_libraries(aimer_test PRIVATE camera detector solver tracker aimer gimbal)
set_target_properties(aimer_test PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_subdirectory(calibration)
add_subdirectory(apps)
