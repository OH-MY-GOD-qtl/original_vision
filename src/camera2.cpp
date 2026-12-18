#include "camera2.hpp"

#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include <librealsense2/rs.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

// 设备断开/底层 IO 故障，或重开流阶段找不到设备（UNKNOWN），交给 read() 重试
bool retryable(const rs2::error &e, bool opening)
{
    const auto type = e.get_type();
    return type == RS2_EXCEPTION_TYPE_CAMERA_DISCONNECTED || type == RS2_EXCEPTION_TYPE_BACKEND ||
           type == RS2_EXCEPTION_TYPE_IO || (opening && type == RS2_EXCEPTION_TYPE_UNKNOWN);
}

// 流配置：按序列号锁定设备；默认彩色档只有 30fps，显式开 640×480 BGR8@60 直出
void configure_stream(rs2::config &cfg, const std::string &serial)
{
    if (!serial.empty())
        cfg.enable_device(serial);
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 60);
}

// 设备选项跨进程保留，开流后显式重设：全局时间、曝光、白平衡
void configure_sensor(const rs2::sensor &sensor, double exposure_ms)
{
    sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1); // 帧戳用主机系统时钟
    sensor.set_option(RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE, 1);
    const bool manual = exposure_ms > 0;
    sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, !manual);
    if (manual)
        sensor.set_option(RS2_OPTION_EXPOSURE, exposure_ms * 10.0); // 配置为 ms，SDK 为 0.1ms
}

// 系统时钟零点到 steady_clock 的差，开流时记一次
std::chrono::nanoseconds steady_offset()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch() -
        std::chrono::system_clock::now().time_since_epoch());
}

// 等一帧：单次超时再等一次，连续 2 × 500ms 没来帧返回空 frameset
rs2::frameset wait_frames(rs2::frame_queue &queue)
{
    constexpr unsigned timeout_ms = 500;
    rs2::frameset frames;
    if (!queue.try_wait_for_frame(&frames, timeout_ms) &&
        !queue.try_wait_for_frame(&frames, timeout_ms))
        return {};
    return frames;
}

// 只读借用 SDK 的 BGR8 缓冲，copyTo 按源图和目标图各自的行跨度拷贝
void copy_image(const rs2::video_frame &color, cv::Mat &img)
{
    const cv::Mat view(color.get_height(), color.get_width(), CV_8UC3,
                       const_cast<void *>(color.get_data()), color.get_stride_in_bytes());
    view.copyTo(img);
}

// 只有全局时间域的读出时刻和两个设备时间戳都可用，才能换算曝光中点
std::optional<std::chrono::steady_clock::time_point>
exposure_mid(const rs2::video_frame &color, std::chrono::nanoseconds epoch_offset)
{
    if (color.get_frame_timestamp_domain() != RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME ||
        !color.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP) ||
        !color.supports_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP))
        return std::nullopt;

    const long long frame_us = color.get_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP);
    const long long sensor_us = color.get_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP);
    const double mid_ms = color.get_timestamp() - (frame_us - sensor_us) / 1000.0;
    if (!std::isfinite(mid_ms) || mid_ms <= 0)
        return std::nullopt;

    // 系统时钟毫秒 → steady_clock，时间戳跟着数据走
    const auto since_sys_epoch = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(mid_ms / 1000.0));
    return std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            since_sys_epoch + epoch_offset));
}

} // namespace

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
    configure_stream(cfg, serial_);

    auto stream = std::make_unique<Stream>();
    const auto device = stream->pipeline.start(cfg, stream->queue).get_device();
    if (serial_.empty())
        serial_ = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);

    configure_sensor(device.first<rs2::color_sensor>(), exposure_ms_);
    epoch_offset_ = steady_offset();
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
            if (!retryable(e, !stream_))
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
    // 刚开流时全局时间可能还没就绪。跳过这些帧，持续缺失时明确报错
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    do
    {
        const rs2::frameset frames = wait_frames(stream_->queue);
        if (!frames)
            return false;
        const rs2::video_frame color = frames.get_color_frame();
        if (!color)
            return false;

        const auto timestamp = exposure_mid(color, epoch_offset_);
        if (!timestamp)
            continue;
        copy_image(color, frame.img);
        frame.timestamp = *timestamp;
        return true;
    } while (std::chrono::steady_clock::now() < deadline);

    throw std::runtime_error("D435 持续无法获取曝光中点，请检查全局时间和帧元数据");
}

} // namespace vision
