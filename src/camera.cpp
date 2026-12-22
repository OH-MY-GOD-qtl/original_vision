#include "camera.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "MvCameraControl.h"

namespace
{

constexpr int warmup_frames = 100; // 对时预热帧数，实测 100 帧取到的最小值与 400 帧相差不到 25us
constexpr unsigned timeout_ms = 500; // 单次取帧超时，无数据/超时/残帧会立即原管线重试一次

// 只有设备或传输故障交给 read() 重连，其余错误直接报告给调用方
struct RetryableCameraError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

// 偶发超时或残帧：在原管线上立即重试一次
bool transient(unsigned code)
{
    return code == MV_E_NODATA || code == MV_E_TIMEOUT || code == MV_E_ABNORMAL_IMAGE ||
           code == MV_E_IMAGE_HEIGHT || code == MV_E_IMAGE_INFO_INVALID;
}

// 设备或传输故障：关掉旧句柄再重连
bool retryable(unsigned code)
{
    if (transient(code))
        return true;
    switch (code)
    {
    case MV_E_DEV_OFFLINE:
    case MV_E_DEV_DISCONNECT:
    case MV_E_NORESPONSE:
    case MV_E_DEV_MSG_TIMEOUT:
    case MV_E_GC_TIMEOUT:
    case MV_E_DEV_BUSY:
    case MV_E_BUSY:
    case MV_E_USB_READ:
    case MV_E_USB_WRITE:
    case MV_E_USB_DEVICE:
        return true;
    default:
        return false;
    }
}

// 报错统一带操作名与错误码；可重试错误交给 read() 重连
void check(unsigned code, const char *operation)
{
    if (code == MV_OK)
        return;

    char message[160];
    std::snprintf(message, sizeof(message), "%s 失败 (0x%08X)", operation, code);
    if (retryable(code))
        throw RetryableCameraError(message);
    throw std::runtime_error(message);
}

// 析构和异常清理期间不能再次抛异常
void check_cleanup(unsigned code, const char *operation) noexcept
{
    if (code != MV_OK)
        std::fprintf(stderr, "[Camera] %s 失败 (0x%08X)\n", operation, code);
}

// 图像缓冲只负责 RAII：接管已取得的帧，析构时归还 SDK
struct ImageBuffer
{
    void *handle;
    MV_FRAME_OUT raw;

    ImageBuffer(void *h, MV_FRAME_OUT frame) : handle(h), raw(frame) {}

    ImageBuffer(const ImageBuffer &) = delete;
    ImageBuffer &operator=(const ImageBuffer &) = delete;

    ImageBuffer(ImageBuffer &&other) noexcept : handle(other.handle), raw(other.raw)
    {
        other.handle = nullptr;
    }

    ~ImageBuffer()
    {
        if (handle)
            check_cleanup(MV_CC_FreeImageBuffer(handle, &raw), "FreeImageBuffer");
    }
};

// 帧完整性：长度不足返回 false（残帧）；像素格式不符直接报错
bool valid_frame(const MV_FRAME_OUT &raw)
{
    const auto &info = raw.stFrameInfo;
    const size_t bytes = size_t(info.nWidth) * info.nHeight;
    if (!raw.pBufAddr || bytes == 0 || info.nFrameLen < bytes)
        return false;
    if (info.enPixelType != PixelType_Gvsp_BayerRG8)
        throw std::runtime_error("海康相机返回的像素格式与 BayerRG8 不符");
    return true;
}

// 取一帧有效图像缓冲：瞬时错误丢弃后原管线再试一次，仍失败交给 read() 重连
ImageBuffer grab_buffer(void *handle)
{
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        MV_FRAME_OUT raw{};
        const unsigned code = MV_CC_GetImageBuffer(handle, &raw, timeout_ms);
        if (code == MV_OK)
        {
            ImageBuffer buffer(handle, raw);
            if (valid_frame(buffer.raw))
                return buffer;
            continue; // 残帧：buffer 析构归还后立即再取
        }
        if (attempt == 0 && transient(code))
            continue;
        check(code, "GetImageBuffer");
    }
    throw RetryableCameraError("GetImageBuffer 连续残帧");
}

// 曝光开始的设备时间戳，高低 32 位拼接，每个计数为 10ns
std::chrono::nanoseconds device_time(const MV_FRAME_OUT &frame)
{
    const auto &info = frame.stFrameInfo;
    const auto ticks = (static_cast<unsigned long long>(info.nDevTimeStampHigh) << 32) |
                       info.nDevTimeStampLow;
    return std::chrono::nanoseconds(ticks * 10);
}

// 枚举后按序列号挑设备；首次打开记录序列号，之后只认同一台
const MV_CC_DEVICE_INFO *select_device(const MV_CC_DEVICE_INFO_LIST &list, std::string &serial)
{
    for (unsigned i = 0; i < list.nDeviceNum; ++i)
    {
        const auto *info = list.pDeviceInfo[i];
        if (!info)
            continue;
        const auto &sn = info->SpecialInfo.stUsb3VInfo.chSerialNumber;
        const auto *text = reinterpret_cast<const char *>(sn);
        const std::string id(text, strnlen(text, sizeof(sn)));
        if (id.empty() || (!serial.empty() && id != serial))
            continue;
        serial = id;
        return info;
    }
    return nullptr;
}

// 下发相机参数并读回实际曝光时长，返回一半（ns）
std::chrono::nanoseconds configure(void *handle, double exposure_us, double gain)
{
    check(MV_CC_SetEnumValue(handle, "PixelFormat", PixelType_Gvsp_BayerRG8), "PixelFormat");
    check(MV_CC_SetEnumValue(handle, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF), "ExposureAuto");
    check(MV_CC_SetFloatValue(handle, "ExposureTime", exposure_us), "ExposureTime");
    check(MV_CC_SetEnumValue(handle, "GainAuto", MV_GAIN_MODE_OFF), "GainAuto");
    check(MV_CC_SetFloatValue(handle, "Gain", gain), "Gain");
    check(MV_CC_SetEnumValue(handle, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS),
          "BalanceWhiteAuto");

    MVCC_FLOATVALUE actual{};
    check(MV_CC_GetFloatValue(handle, "ExposureTime", &actual), "读回 ExposureTime");
    if (!std::isfinite(actual.fCurValue) || actual.fCurValue <= 0)
        throw std::runtime_error("海康相机读回的 ExposureTime 无效");
    // 实际曝光单位为 µs，换成 ns 后取一半
    return std::chrono::nanoseconds(std::llround(actual.fCurValue * 500.0));
}

// BayerRG8 转图；倒装在转码后翻，不能翻 bayer_
void to_image(const cv::Mat &bayer, bool flip_180, cv::Mat &img)
{
    cv::cvtColor(bayer, img, cv::COLOR_BayerRG2RGB); // 本机相位与 OpenCV 命名相反
    if (flip_180)
        cv::flip(img, img, -1); // 倒装：转 180° 后与正装等价，RGGB 翻 bayer_ 会变 BGGR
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
    open(); // 首次打开失败直接抛出
}

Camera::~Camera()
{
    // 不调 MV_CC_Finalize：那是 SDK 全局反初始化，会把同进程其它实例一起拆掉
    close();
}

void Camera::open()
{
    MV_CC_DEVICE_INFO_LIST list{};
    check(MV_CC_EnumDevices(MV_USB_DEVICE, &list), "EnumDevices");
    const MV_CC_DEVICE_INFO *device = select_device(list, serial);
    if (!device)
        throw RetryableCameraError(serial.empty() ? "未找到带序列号的海康 USB 相机" :
                                                 "等待原相机 " + serial);

    try
    {
        check(MV_CC_CreateHandle(&handle, device), "CreateHandle");
        check(MV_CC_OpenDevice(handle), "OpenDevice");
        opened = true;

        exposure_half = configure(handle, exposure_us, gain);

        check(MV_CC_StartGrabbing(handle), "StartGrabbing");
        grabbing = true;
        anchor_clock();
    }
    catch (...)
    {
        close();
        throw;
    }
}

void Camera::close() noexcept
{
    if (handle == nullptr)
        return;
    if (grabbing)
        check_cleanup(MV_CC_StopGrabbing(handle), "StopGrabbing");
    if (opened)
        check_cleanup(MV_CC_CloseDevice(handle), "CloseDevice");
    check_cleanup(MV_CC_DestroyHandle(handle), "DestroyHandle");
    handle = nullptr;
    opened = grabbing = false;
}

void Camera::anchor_clock()
{
    // 首帧带着流建立开销，拿它对时会让之后每一帧都偏晚几百微秒，取预热里最快的一帧
    auto anchor = std::chrono::steady_clock::time_point::max();
    for (int i = 0; i < warmup_frames; ++i)
    {
        const ImageBuffer buffer = grab_buffer(handle);
        const auto now = std::chrono::steady_clock::now();
        const auto epoch = now - device_time(buffer.raw); // 这一帧算出来的设备零点

        if (epoch < anchor)
            anchor = epoch;
    }

    host_epoch = anchor - exposure_half * 2; // 到手是曝光结束，退掉一个曝光就是曝光开始
}

void Camera::read(Frame &frame)
{
    static const std::atomic_bool never_stop{false};
    unsigned number;
    read(frame, number, never_stop);
}

bool Camera::read(Frame &frame, unsigned &number, const std::atomic_bool &stop)
{
    bool reconnecting = false;
    while (true)
    {
        if (stop)
            return false;
        try
        {
            if (!handle)
                open();
            const ImageBuffer buffer = grab_buffer(handle);
            const auto &info = buffer.raw.stFrameInfo;
            bayer_.create(info.nHeight, info.nWidth, CV_8U); // 尺寸不变就复用
            std::memcpy(bayer_.data, buffer.raw.pBufAddr, size_t(info.nWidth) * info.nHeight);
            number = info.nFrameNum;
            frame.timestamp = host_epoch + device_time(buffer.raw) + exposure_half;
            break; // 离开作用域就归还 SDK 缓冲，转码放在后面
        }
        catch (const RetryableCameraError &e)
        {
            if (!reconnecting)
                std::fprintf(stderr, "[Camera] %s，正在重连 %s\n", e.what(), serial.c_str());
            reconnecting = true;
            close();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    if (reconnecting)
        std::fprintf(stderr, "[Camera] %s 已恢复取流\n", serial.c_str());
    to_image(bayer_, flip_180, frame.img);
    return true;
}

} // namespace vision
