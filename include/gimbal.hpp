#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>

#include "command.hpp"

namespace vision
{

enum class SerialMode
{
    Default, // 按 com_port 配置决定是否打开
    Offline  // 忽略串口路径，保留配置弹速
};

// 云台：指令 ↔ 下位机串口，只管通信，不管弹道
class Gimbal
{
  public:
    explicit Gimbal(const std::string &config_path, SerialMode mode = SerialMode::Default);
    ~Gimbal();

    Gimbal(const Gimbal &) = delete; // 句柄独占，不许拷贝
    Gimbal &operator=(const Gimbal &) = delete;

    bool opened() const { return fd_ >= 0; }
    void read(); // 非阻塞读完串口，状态取最新一帧
    void send(const Command &command);

    // 0 不控制，1 控制不开火，2 控制并开火；判定只走这一处
    static uint8_t mode_of(const Command &command);

    // yaw 是小 yaw 相对自身零位的角度。零位随大 yaw 一起转动。
    struct Attitude
    {
        std::chrono::steady_clock::time_point t;
        double yaw = 0.0;
        double pitch = 0.0;
        double sample_gap_s = 0.0; // 最近一条串口记录距查询时刻的时间，-1 表示暂无记录
    };

    Attitude attitude_at(std::chrono::steady_clock::time_point t) const; // 在姿态历史上插值

    double bullet_speed() const { return bullet_speed_; }
    double yaw() const { return yaw_; }
    double pitch() const { return pitch_; }
    double yaw_vel() const { return yaw_vel_; }
    double pitch_vel() const { return pitch_vel_; }

  private:
    int fd_ = -1;                  // 串口文件描述符
    std::string rx_;               // 尚未凑满一帧的残留字节
    std::deque<Attitude> history_; // 每收到一帧记一条，尾部最新，供按时刻插值

    double yaw_ = 0.0;        // 小 yaw 角，rad，正为向右
    double pitch_ = 0.0;      // 云台俯仰角，rad，正为向上
    double yaw_vel_ = 0.0;    // 小 yaw 轴角速度，rad/s
    double pitch_vel_ = 0.0;  // 俯仰角速度，rad/s，正为向上
    double bullet_speed_;     // 弹速，m/s
};

} // namespace vision
