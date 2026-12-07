#include "camera.hpp"

#include <cstring>
#include <stdexcept>
#include <thread>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "MvCameraControl.h"

namespace
{

constexpr int warmup_frames = 100; // 对时预热帧数，实测 100 帧取到的最小值与 400 帧相差不到 25us

// 设备时间戳：高 32 位拼低 32 位，单位 10ns，标记曝光开始
unsigned long long device_time(const MV_FRAME_OUT &frame)
{
    return (static_cast<unsigned long long>(frame.stFrameInfo.nDevTimeStampHigh) << 32) |
           frame.stFrameInfo.nDevTimeStampLow;
}

// 设备时间戳（10ns 计数）转成时长
std::chrono::nanoseconds ticks(unsigned long long dev)
{
    return std::chrono::nanoseconds(static_cast<long long>(dev) * 10);
}

} // namespace

namespace vision
{

Camera::Camera(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path); // 缺少配置项或类型错误会抛异常
    const double exposure_ms = yaml["exposure_ms"].as<double>();
    gain = yaml["gain"].as<double>();

    const int flip_deg = yaml["image_flip"].as<int>(); // 0 正装，180 倒装
    if (flip_deg != 0 && flip_deg != 180)
        throw std::runtime_error("image_flip 只支持 0 或 180");
    flip_180 = flip_deg == 180;

    exposure_us = exposure_ms * 1000.0; // 配置为 ms，SDK 为 us
    exposure_half = std::chrono::microseconds(static_cast<long long>(exposure_us / 2));

    if (!open())
        throw std::runtime_error("相机打不开");
}

Camera::~Camera()
{
    // 不调 MV_CC_Finalize：那是 SDK 全局反初始化，会把同进程其它实例一起拆掉
    close();
}

bool Camera::open()
{
    MV_CC_DEVICE_INFO_LIST list{};
    MV_CC_EnumDevices(MV_USB_DEVICE, &list);
    if (list.nDeviceNum == 0)
        return false; // 掉线期间枚举不到设备，list 零初始化

    MV_CC_CreateHandle(&handle, list.pDeviceInfo[0]);
    if (MV_CC_OpenDevice(handle) != MV_OK)
    {
        close();
        return false;
    }

    MV_CC_SetEnumValue(handle, "PixelFormat", PixelType_Gvsp_BayerRG8); // read() 的转码依赖它
    MV_CC_SetEnumValue(handle, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
    MV_CC_SetFloatValue(handle, "ExposureTime", exposure_us);
    MV_CC_SetEnumValue(handle, "GainAuto", MV_GAIN_MODE_OFF);
    MV_CC_SetFloatValue(handle, "Gain", gain);
    MV_CC_SetEnumValue(handle, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);

    MV_CC_StartGrabbing(handle); // 参数全部下发后才开流

    if (!anchor_clock())
    {
        close();
        return false;
    }
    return true;
}

void Camera::close()
{
    if (handle == nullptr)
        return;
    MV_CC_StopGrabbing(handle);
    MV_CC_CloseDevice(handle);
    MV_CC_DestroyHandle(handle);
    handle = nullptr;
}

bool Camera::anchor_clock()
{
    // 首帧带着流建立开销，拿它对时会让之后每一帧都偏晚几百微秒，取预热里最快的一帧
    auto anchor = std::chrono::steady_clock::time_point::max();
    for (int i = 0; i < warmup_frames; ++i)
    {
        MV_FRAME_OUT raw{};
        if (MV_CC_GetImageBuffer(handle, &raw, 1000) != MV_OK)
            return false; // 刚开流就取不到，交给调用方重连

        const auto now = std::chrono::steady_clock::now();
        const auto epoch = now - ticks(device_time(raw)); // 这一帧算出来的设备零点
        MV_CC_FreeImageBuffer(handle, &raw);

        if (epoch < anchor)
            anchor = epoch;
    }

    host_epoch = anchor - exposure_half * 2; // 到手是曝光结束，退掉一个曝光就是曝光开始
    return true;
}

void Camera::read(Frame &frame)
{
    MV_FRAME_OUT raw{};
    while (MV_CC_GetImageBuffer(handle, &raw, 1000) != MV_OK) // 1s 取不到帧就是掉线了
    {
        close();
        while (!open())
            std::this_thread::sleep_for(std::chrono::milliseconds(100)); // 等 USB 重新枚举
    }

    // 先拷出来归还 SDK 缓冲再转码：Bayer→RGB 有 10ms 长尾，占着缓冲会让相机丢帧
    const size_t bytes = size_t(raw.stFrameInfo.nWidth) * raw.stFrameInfo.nHeight;
    bayer_.create(raw.stFrameInfo.nHeight, raw.stFrameInfo.nWidth, CV_8U); // 尺寸不变就复用
    std::memcpy(bayer_.data, raw.pBufAddr, bytes);

    // 设备戳打在曝光开始，加一半才是曝光中点
    frame.timestamp = host_epoch + ticks(device_time(raw)) + exposure_half;

    MV_CC_FreeImageBuffer(handle, &raw);

    cv::cvtColor(bayer_, frame.img, cv::COLOR_BayerRG2RGB); // 写进 frame.img，复用其内存
    // 倒装：转 180° 后与正装等价；不能翻 bayer_，RGGB 会变 BGGR、红蓝互换
    if (flip_180)
        cv::flip(frame.img, frame.img, -1);
}

} // namespace vision
