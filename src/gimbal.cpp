#include "gimbal.hpp"
#include "angle.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <yaml-cpp/yaml.h>

namespace
{

// 1.1 电控 → 视觉，28 字节，小端
struct __attribute__((packed)) FrameFromGimbal
{
    uint8_t head[2];
    float yaw;
    float yaw_vel;
    float pitch;
    float pitch_vel;
    float bullet_speed;
    int32_t id;
    uint16_t crc16;
};

// 1.2 视觉 → 电控，29 字节，小端
struct __attribute__((packed)) FrameToGimbal
{
    uint8_t head[2];
    uint8_t mode;
    float yaw;
    float yaw_vel;
    float yaw_acc;
    float pitch;
    float pitch_vel;
    float pitch_acc;
    uint16_t crc16;
};

static_assert(sizeof(FrameFromGimbal) == 28, "接收帧必须是 28 字节");
static_assert(sizeof(FrameToGimbal) == 29, "发送帧必须是 29 字节");

constexpr char frame_head[] = "DX"; // 帧头，收发双向，只此一份
constexpr size_t history_len = 32;  // 200Hz 下 160ms，远大于帧年龄
// 弹速低于此值（m/s）视为无效：电控没接裁判系统时会回 0，拿去做除零会算出 NaN 弹道
constexpr float min_bullet_speed = 12.0f;

// CRC16：查表右移，反射多项式 0x8408，初值 0xFFFF，无最终异或
uint16_t crc16(const uint8_t *data, size_t len)
{
    static const auto table = []
    {
        std::array<uint16_t, 256> t{};
        for (int i = 0; i < 256; ++i)
        {
            uint16_t crc = static_cast<uint16_t>(i);
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc & 1) ? static_cast<uint16_t>((crc >> 1) ^ 0x8408)
                                : static_cast<uint16_t>(crc >> 1);
            t[static_cast<size_t>(i)] = crc;
        }
        return t;
    }();

    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i)
        crc = static_cast<uint16_t>((crc >> 8) ^ table[(crc ^ data[i]) & 0xFF]);
    return crc;
}

// 只映射几档常用波特率，其余按 115200 处理
speed_t baud_speed(int baud)
{
    switch (baud)
    {
    case 921600:
        return B921600;
    case 460800:
        return B460800;
    case 230400:
        return B230400;
    default:
        return B115200;
    }
}

} // namespace

namespace vision
{

Gimbal::Gimbal(const std::string &config_path, SerialMode mode)
{
    const YAML::Node yaml = YAML::LoadFile(config_path); // 缺少配置项或类型错误会抛异常
    bullet_speed_ = yaml["bullet_speed"].as<double>();
    const std::string port = mode == SerialMode::Offline ? "" : yaml["com_port"].as<std::string>();
    if (port.empty())
        return; // 留空则不接串口，姿态固定为 0，纯离线调试

    const int baud = yaml["baud_rate"].as<int>();

    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK); // 电控高频发送时写不能阻塞视觉循环
    if (fd_ < 0)
        throw std::runtime_error("打不开串口 " + port + "：" + std::strerror(errno) +
                                 "（EACCES 表示当前用户不在 dialout 组，或设备被占用）");

    termios tio{};
    ::tcgetattr(fd_, &tio);
    ::cfmakeraw(&tio);                           // 关掉行缓冲、回显和特殊字符处理
    tio.c_cflag |= CLOCAL | CREAD;               // 忽略调制解调器线，允许接收
    tio.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS); // 8N1，无硬件流控
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |= CS8;
    tio.c_cc[VMIN] = 0;  // 读不阻塞
    tio.c_cc[VTIME] = 0;
    ::cfsetispeed(&tio, baud_speed(baud));
    ::cfsetospeed(&tio, baud_speed(baud));
    ::tcsetattr(fd_, TCSANOW, &tio);
}

Gimbal::~Gimbal()
{
    if (fd_ < 0)
        return;
    ::tcdrain(fd_); // 等积压字节发完再关：close 会把没发出的最后一帧（常是 mode 0）丢掉
    ::close(fd_);
}

void Gimbal::read()
{
    if (fd_ < 0)
        return; // 离线模式，没有串口可读

    uint8_t chunk[256];
    ssize_t n;
    bool fresh = false;
    while ((n = ::read(fd_, chunk, sizeof chunk)) > 0) // 一直读到 EAGAIN，积压不会跨周期累积
    {
        rx_.append(reinterpret_cast<char *>(chunk), static_cast<size_t>(n));
        fresh = true;
    }
    if (!fresh)
        return; // 没有新字节，半帧留着等下一批

    // 一批字节共用一个到达时刻：帧的真实采样时刻无从得知，只能记"什么时候读到"
    const auto stamp = std::chrono::steady_clock::now();

    while (!rx_.empty())
    {
        const size_t head = rx_.find(frame_head);
        if (head == std::string::npos)
        {
            const bool keep = rx_.back() == frame_head[0]; // 末尾的 'D' 可能是下一帧的帧头
            rx_.erase(0, rx_.size() - (keep ? 1 : 0));
            return;
        }
        if (rx_.size() < head + sizeof(FrameFromGimbal))
        {
            rx_.erase(0, head);
            return;
        }

        FrameFromGimbal frame;
        std::memcpy(&frame, rx_.data() + head, sizeof frame);
        rx_.erase(0, head + sizeof frame); // 校验不过也吃掉，从下一个字节重新找帧头
        if (crc16(reinterpret_cast<const uint8_t *>(&frame), sizeof frame - 2) != frame.crc16)
            continue;

        yaw_ = -frame.yaw;
        pitch_ = frame.pitch;
        yaw_vel_ = -frame.yaw_vel;
        pitch_vel_ = frame.pitch_vel;
        // 弹速异常（未接裁判系统时电控回 0）就沿用配置值，别把 0 传下去除零
        if (frame.bullet_speed > min_bullet_speed)
            bullet_speed_ = frame.bullet_speed;

        history_.push_back({stamp, yaw_, pitch_});
        if (history_.size() > history_len)
            history_.pop_front();
    }
}

Gimbal::Attitude Gimbal::attitude_at(std::chrono::steady_clock::time_point t) const
{
    if (history_.empty())
        return {t, yaw_, pitch_, -1.0}; // 还没收到过帧（离线模式），退回当前值
    const auto gap = [t](const Attitude &sample)
    {
        return std::abs(std::chrono::duration<double>(t - sample.t).count());
    };
    if (t <= history_.front().t || t >= history_.back().t)
    {
        auto endpoint = t <= history_.front().t ? history_.front() : history_.back();
        endpoint.sample_gap_s = gap(endpoint);
        return endpoint;
    }

    const auto hi = std::lower_bound(
        history_.begin(), history_.end(), t,
        [](const Attitude &a, std::chrono::steady_clock::time_point v) { return a.t < v; });
    const Attitude &b = *hi;
    const Attitude &a = *(hi - 1);

    const double span = std::chrono::duration<double>(b.t - a.t).count();
    const double k = std::chrono::duration<double>(t - a.t).count() / span;
    const double dyaw = std::remainder(b.yaw - a.yaw, 2.0 * pi); // 走最短弧，防 ±π 折返
    return {t, a.yaw + k * dyaw, a.pitch + k * (b.pitch - a.pitch), std::min(gap(a), gap(b))};
}

uint8_t Gimbal::mode_of(const Command &command)
{
    if (!command.control)
        return 0; // 归零完成，交还云台
    return command.shoot ? 2 : 1;
}

void Gimbal::send(const Command &command)
{
    if (fd_ < 0)
        return; // 离线模式，无处可发

    FrameToGimbal frame{};
    std::memcpy(frame.head, frame_head, sizeof frame.head);
    frame.mode = mode_of(command);
    frame.yaw = static_cast<float>(-command.yaw);
    frame.yaw_vel = static_cast<float>(-command.yaw_vel);
    frame.yaw_acc = static_cast<float>(-command.yaw_acc);
    frame.pitch = static_cast<float>(command.pitch);
    frame.pitch_vel = static_cast<float>(command.pitch_vel);
    frame.pitch_acc = static_cast<float>(command.pitch_acc);
    frame.crc16 =
        crc16(reinterpret_cast<const uint8_t *>(&frame), sizeof frame - 2); // 从帧头算到 crc16 之前

    ::write(fd_, &frame, sizeof frame); // 非阻塞写，电控一时收不下就丢掉这帧，靠帧头 + CRC 重新对齐
}

} // namespace vision
