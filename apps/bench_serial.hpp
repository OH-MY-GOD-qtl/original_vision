#pragma once

#include <cstdio>
#include <optional>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "gimbal.hpp"

namespace bench
{
enum class SerialMode
{
    Default,
    Offline
};

// 在打开任何硬件前拒绝拼错或冲突的选项。
inline std::optional<SerialMode> parse_mode(int argc, char **argv, bool *manual = nullptr)
{
    SerialMode mode = SerialMode::Default;
    bool valid = argc >= 2 && argv[1][0] != '-';
    for (int i = 2; valid && i < argc; ++i)
    {
        const std::string_view option(argv[i]);
        if (manual && option == "--manual")
            *manual = true;
        else if (mode == SerialMode::Default && option == "--offline")
            mode = SerialMode::Offline;
        else
            valid = false;
    }
    if (valid)
        return mode;
    std::fprintf(stderr, "用法：%s configs/auto_aim.yaml%s [--offline]\n", argv[0],
                 manual ? " [--manual]" : "");
    return std::nullopt;
}

// 所有上机工具共用串口开关。是否生成和下发指令由各工具决定。
class TestGimbal
{
  public:
    TestGimbal(const std::string &path, SerialMode mode)
    {
        const auto cfg = YAML::LoadFile(path);
        if (mode == SerialMode::Offline || cfg["com_port"].as<std::string>().empty())
        {
            speed_ = cfg["bullet_speed"].as<double>();
            std::fprintf(stderr, "[offline] 不打开串口，使用零姿态和配置弹速\n");
            return;
        }
        device_.emplace(path);
        std::fprintf(stderr, "[串口] 已打开，读取回传\n");
    }

    bool opened() const { return device_.has_value(); }

    void read()
    {
        if (device_)
            device_->read();
    }

    vision::Gimbal::Attitude attitude_at(std::chrono::steady_clock::time_point exposure) const
    {
        if (!device_)
            return {exposure, 0, 0, -1};
        return device_->attitude_at(exposure);
    }

    vision::Gimbal::Attitude sample(std::chrono::steady_clock::time_point exposure)
    {
        read();
        return attitude_at(exposure);
    }

    void send(const vision::Command &command)
    {
        if (device_)
            device_->send(command);
    }

    double bullet_speed() const { return device_ ? device_->bullet_speed() : speed_; }
    double yaw() const { return device_ ? device_->yaw() : 0; }
    double pitch() const { return device_ ? device_->pitch() : 0; }
    double yaw_vel() const { return device_ ? device_->yaw_vel() : 0; }
    double pitch_vel() const { return device_ ? device_->pitch_vel() : 0; }

  private:
    std::optional<vision::Gimbal> device_;
    double speed_ = 0;
};
} // namespace bench
