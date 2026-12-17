#pragma once

#include <chrono>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "camera.hpp"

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

    void read(Frame &frame); // 掉线时阻塞重连，拿到新图和曝光中点时刻才返回

  private:
    void open();                   // 首次打开和重连共用，重新下发相机参数
    bool read_frame(Frame &frame); // 取不到彩色帧时返回 false

    struct Stream;
    std::unique_ptr<Stream> stream_; // 管线和帧队列一起重建，SDK 头不进本头
    std::string serial_;             // 重连只找首次打开的那台相机
    double exposure_ms_ = 0.0;       // 0 自动，>0 手动，ms
    std::chrono::nanoseconds epoch_offset_{}; // 系统时钟零点到 steady_clock 的差
};

} // namespace vision
