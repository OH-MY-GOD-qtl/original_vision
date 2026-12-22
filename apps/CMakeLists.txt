add_executable(auto_aim auto_aim.cpp)
target_link_libraries(auto_aim PRIVATE camera detector solver tracker aimer gimbal)
set_target_properties(auto_aim PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

# 双路只读观察工具，只收串口回传，向本机 PlotJuggler 推送状态
add_executable(omni_aim omni_aim.cpp)
target_link_libraries(omni_aim PRIVATE camera camera2 detector solver tracker gimbal plotter viz
                                       yaml-cpp Threads::Threads)
set_target_properties(omni_aim PROPERTIES BUILD_RPATH
  "${SDK}/lib/${SDK_ARCH};${REALSENSE_SDK}/lib/${SDK_ARCH}")
