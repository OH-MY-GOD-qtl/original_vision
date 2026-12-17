#include "camera2.hpp"

#include <opencv2/imgproc.hpp>
#include <librealsense2/rs.hpp>
#include <yaml-cpp/yaml.h>

namespace vision
{

Camera2::Camera2(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);
    const double exposure_ms = yaml["d435_exposure_ms"].as<double>(); // 0 自动，>0 手动

    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR); // 不配分辨率/帧率，走 SDK 默认彩色档 640×480 RGB8@30

    pipeline_ = std::make_unique<rs2::pipeline>();
    const rs2::pipeline_profile profile =
        pipeline_->start(cfg); // 设备不在直接抛异常

    // 设备选项跨进程保留，开流后显式重设：全局时间、曝光、白平衡
    const rs2::sensor sensor = profile.get_device().first<rs2::color_sensor>();
    sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1); // 帧戳用主机系统时钟
    sensor.set_option(RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE, 1);
    if (exposure_ms > 0)
    {
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0);
        sensor.set_option(RS2_OPTION_EXPOSURE, exposure_ms * 10.0); // 配置为 ms，SDK 为 0.1ms
    }
    else
        sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1);

    epoch_offset_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch() -
        std::chrono::system_clock::now().time_since_epoch());
}

Camera2::~Camera2()
{
    pipeline_->stop();
}

void Camera2::read(Frame &frame)
{
    const rs2::frameset frames = pipeline_->wait_for_frames();
    const rs2::video_frame color = frames.get_color_frame();

    // 默认流是 RGB8，转成与 Camera 同序的 BGR 写进 frame.img（尺寸不变就复用）
    const cv::Mat rgb(color.get_height(), color.get_width(), CV_8UC3,
                      const_cast<void *>(color.get_data()));
    cv::cvtColor(rgb, frame.img, cv::COLOR_RGB2BGR);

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
}

} // namespace vision
