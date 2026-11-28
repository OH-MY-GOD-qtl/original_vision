#pragma once

#include <cstdint>
#include <string>

#include "command.hpp"

namespace vision
{

// 云台：指令 ↔ 下位机串口，只管通信，不管弹道
class Gimbal
{
  public:
    explicit Gimbal(const std::string &config_path);
    ~Gimbal();

    Gimbal(const Gimbal &) = delete; // 句柄独占，不许拷贝
    Gimbal &operator=(const Gimbal &) = delete;

    void read(); // 非阻塞读完串口，状态取最新一帧
    void send(const Command &command);

    // 1 控制云台不开火，2 控制并开火；开火决策只走这一处
    static uint8_t mode_of(const Command &command) { return command.shoot ? 2 : 1; }

    double bullet_speed() const { return bullet_speed_; }
    double yaw() const { return yaw_; }
    double pitch() const { return pitch_; }
    double yaw_vel() const { return yaw_vel_; }
    double pitch_vel() const { return pitch_vel_; }

  private:
    int fd_ = -1;    // 串口文件描述符
    std::string rx_; // 尚未凑满一帧的残留字节

    double yaw_ = 0.0;        // 相机光轴的世界偏航角，rad
    double pitch_ = 0.0;      // 相机光轴的世界俯仰角，rad，正为向上
    double yaw_vel_ = 0.0;    // 世界偏航角速度，rad/s
    double pitch_vel_ = 0.0;  // 世界俯仰角速度，rad/s，正为向上
    double bullet_speed_;     // 弹速，m/s
};

} // namespace vision
