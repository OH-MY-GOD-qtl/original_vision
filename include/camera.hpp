#pragma once

#include <chrono>
#include <string>

#include <opencv2/core.hpp>

namespace vision
{

// 一帧：图像与曝光中点时刻绑在一起，不会配错
struct Frame
{
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
};

// 海康相机：构造即打开、取流、对时，析构自动释放
class Camera
{
  public:
    explicit Camera(const std::string &config_path);
    ~Camera();

    Camera(const Camera &) = delete; // 句柄独占，不许拷贝
    Camera &operator=(const Camera &) = delete;

    void read(Frame &frame); // 掉线时阻塞重连，拿到新图和曝光中点时刻才返回

  private:
    void open();           // 枚举 → 建句柄 → 开流 → 对时，失败时释放已取得的资源
    void close() noexcept; // 只释放本实例的句柄，不碰 SDK 全局状态
    void anchor_clock();   // 预热若干帧，用最快的一帧把设备时钟对到主机时钟
    void grab(Frame &frame); // 取一帧 Bayer 到 bayer_ 并写时间戳，掉线时阻塞重连

    void *handle = nullptr;                             // MV_CC 句柄，用 void* 保持头文件不依赖 SDK
    bool opened = false;                                // OpenDevice 成功
    bool grabbing = false;                              // StartGrabbing 成功
    std::string serial;                                 // 重连只找首次打开的那台相机
    double exposure_us = 0.0;                           // SDK 单位，重连后要重新下发
    double gain = 0.0;                                  // 重连后要重新下发
    bool flip_180 = false;                              // 倒装：把图转 180°，下游一律按正装处理
    std::chrono::nanoseconds exposure_half{0};          // 每次开流时读回的实际曝光时长的一半
    std::chrono::steady_clock::time_point host_epoch{}; // 设备时钟零点对应的主机时刻
    cv::Mat bayer_; // SDK 缓冲的拷贝，复用；转码放在释放缓冲之后，不占相机的队列
};

} // namespace vision
