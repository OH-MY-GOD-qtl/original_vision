#include "camera2.hpp"

#include <cstdio>
#include <cstring>
#include <thread>
#include <utility>

#include <librealsense2/rs.hpp>
#include <yaml-cpp/yaml.h>

namespace vision
{

struct Camera2::Stream
{
    rs2::frame_queue queue{1}; // 只保留最新一帧，用队列等待，避免 SDK 在取帧时自行重开流
    rs2::pipeline pipeline;
};

Camera2::Camera2(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);
    exposure_ms_ = yaml["d435_exposure_ms"].as<double>(); // 0 自动，>0 手动
    open(); // 首次打开失败直接抛出，只有运行中掉线才重试
}

// 管线析构时 SDK 会停流，无需再显式 stop()
Camera2::~Camera2() = default;

void Camera2::open()
{
    rs2::config cfg;
    if (!serial_.empty())
        cfg.enable_device(serial_);
    // 默认彩色档只有 30fps，要 60fps 得显式指定档位：640×480 BGR8@60 直出，免转码
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 60);

    auto stream = std::make_unique<Stream>();
    const auto device = stream->pipeline.start(cfg, stream->queue).get_device();
    if (serial_.empty())
        serial_ = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);

    // 设备选项跨进程保留，开流后显式重设：全局时间、曝光、白平衡
    const rs2::sensor sensor = device.first<rs2::color_sensor>();
    sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1); // 帧戳用主机系统时钟
    sensor.set_option(RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE, 1);
    if (exposure_ms_ > 0)
    {
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0);
        sensor.set_option(RS2_OPTION_EXPOSURE, exposure_ms_ * 10.0); // 配置为 ms，SDK 为 0.1ms
    }
    else
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1);

    epoch_offset_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch() -
        std::chrono::system_clock::now().time_since_epoch());
    stream_ = std::move(stream); // 全部配置成功后才接管，途中抛异常会自动释放临时管线
}

void Camera2::read(Frame &frame)
{
    bool reconnecting = false;
    while (true)
    {
        try
        {
            if (!stream_)
                open();
            if (read_frame(frame))
            {
                if (reconnecting)
                    std::fprintf(stderr, "[D435] 已恢复取流\n");
                return;
            }
            if (!reconnecting)
                std::fprintf(stderr, "[D435] 未收到彩色帧，正在重连\n");
        }
        catch (const rs2::error &e)
        {
            const auto type = e.get_type();
            const bool device_error = type == RS2_EXCEPTION_TYPE_CAMERA_DISCONNECTED ||
                                      type == RS2_EXCEPTION_TYPE_BACKEND ||
                                      type == RS2_EXCEPTION_TYPE_IO;
            // 重新开流时找不到设备可能报 UNKNOWN。读帧时的未知错误保留给调用方
            const bool waiting_for_device = !stream_ && type == RS2_EXCEPTION_TYPE_UNKNOWN;
            if (!device_error && !waiting_for_device)
                throw;
            if (!reconnecting)
                std::fprintf(stderr, "[D435] %s，正在重连\n", e.what());
        }
        reconnecting = true;
        stream_.reset(); // 先释放旧管线和队列，再等 USB 重新枚举
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

bool Camera2::read_frame(Frame &frame)
{
    // 一次超时再等一次，连续 2 × 500ms 无帧才重连
    constexpr unsigned timeout_ms = 500;
    rs2::frameset frames;
    if (!stream_->queue.try_wait_for_frame(&frames, timeout_ms) &&
        !stream_->queue.try_wait_for_frame(&frames, timeout_ms))
        return false;
    if (!frames)
        return false;
    const rs2::video_frame color = frames.get_color_frame();
    if (!color)
        return false;

    // BGR8 与 Camera 的 BayerRG2RGB 输出同序，直接拷进 frame.img
    const int width = color.get_width();
    const int height = color.get_height();
    frame.img.create(height, width, CV_8UC3); // 尺寸不变就复用
    std::memcpy(frame.img.data, color.get_data(), size_t(width) * height * 3);

    // get_timestamp 是读出开始（全局时间域，系统时钟 ms），SENSOR_TIMESTAMP 是曝光中点
    const long long frame_us = color.get_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP);
    const long long sensor_us = color.get_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP);
    const double mid_ms = color.get_timestamp() - (frame_us - sensor_us) / 1000.0;

    // 系统时钟毫秒 → steady_clock，时间戳跟着数据走
    const auto since_sys_epoch = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(mid_ms / 1000.0));
    frame.timestamp = std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            since_sys_epoch + epoch_offset_));
    return true;
}

} // namespace vision
