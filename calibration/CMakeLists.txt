add_executable(capture camera/capture.cpp)
target_link_libraries(capture PRIVATE camera Threads::Threads)
set_target_properties(capture PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(camera_calib camera/camera_calib.cpp)
target_link_libraries(camera_calib PRIVATE ${OpenCV_LIBS} yaml-cpp)

add_executable(handeye_calib camera/handeye_calib.cpp)
target_link_libraries(handeye_calib PRIVATE camera gimbal yaml-cpp Threads::Threads)
set_target_properties(handeye_calib PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(burst_capture camera/burst_capture.cpp)
target_link_libraries(burst_capture PRIVATE camera)
set_target_properties(burst_capture PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(timestamp_check camera/timestamp_check.cpp)
target_link_libraries(timestamp_check PRIVATE camera yaml-cpp)
set_target_properties(timestamp_check PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(detector_tuning detector/detector_tuning.cpp)
target_link_libraries(detector_tuning PRIVATE camera detector)
set_target_properties(detector_tuning PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(thread_scan detector/thread_scan.cpp)
target_link_libraries(thread_scan PRIVATE camera detector)
set_target_properties(thread_scan PROPERTIES BUILD_RPATH "${SDK}/lib/${SDK_ARCH}")

add_executable(measurement_noise tracker/measurement_noise.cpp)
target_link_libraries(measurement_noise PRIVATE detector solver yaml-cpp)

add_executable(drag_fit aimer/drag_fit.cpp)
target_link_libraries(drag_fit PRIVATE yaml-cpp)
