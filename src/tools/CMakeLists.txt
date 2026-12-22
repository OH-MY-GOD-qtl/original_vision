# 仅推送本机 UDP 数据的程序无需链接绘图依赖。
add_library(plotter STATIC plotter.cpp)
target_include_directories(plotter PUBLIC ${CMAKE_SOURCE_DIR}/include)

add_library(viz STATIC viz.cpp)
target_include_directories(viz PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(viz PUBLIC opencv_core PRIVATE opencv_imgproc Eigen3::Eigen)

add_library(statistics STATIC statistics.cpp)
target_include_directories(statistics PUBLIC ${CMAKE_SOURCE_DIR}/include)
