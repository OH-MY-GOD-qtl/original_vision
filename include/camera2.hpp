#pragma once

#include <chrono>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "camera.hpp"

namespace rs2
{
class pipeline;
}

namespace vision
{

// D435 彩色相机：构造即打开、取流，析构自动释放；输出与 Camera 同序的 BGR 图
class Camera2
{
  public:
    explicit Camera2(const std::string &config_path);
    ~Camera2();

    Camera2(const Camera2 &) = delete; // 句柄独占，不许拷贝
    Camera2 &operator=(const Camera2 &) = delete;

    void read(Frame &frame); // 写入 frame.img（复用其内存）与 frame.timestamp（曝光中点）

  private:
    std::unique_ptr<rs2::pipeline> pipeline_; // RealSense 取流管线，SDK 头不进本头
    std::chrono::nanoseconds epoch_offset_{};  // 系统时钟零点到 steady_clock 的差
};

} // namespace vision
