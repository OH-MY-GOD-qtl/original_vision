#pragma once

#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <optional>
#include <thread>

#include "gimbal.hpp"
#include "omni_view.hpp"

namespace omni
{

struct Exposure
{
    double yaw = 0, pitch = 0;
    double gap_ms = -1;
    bool usable = false;
};

struct Feedback
{
    bool enabled = false, valid = false;
    double age_ms = -1;
    double yaw = 0, pitch = 0, yaw_vel = 0, pitch_vel = 0, bullet_speed = 0;
};

// 独立于两路相机轮询，避免相机重连或窗口刷新阻塞串口采样。
// Gimbal 的历史和当前值共用一把锁，外部只取得数值副本。
class Receiver
{
  public:
    explicit Receiver(const std::string &path)
    {
        const auto cfg = YAML::LoadFile(path);
        max_age_ms_ = cfg["omni_view"]["serial_max_age_ms"].as<int>();
        if (max_age_ms_ <= 0)
            throw std::invalid_argument("serial_max_age_ms 必须为正");
        enabled_ = !cfg["com_port"].as<std::string>().empty();
        if (!enabled_)
            return;
        try
        {
            gimbal_.emplace(path);
        }
        catch (const std::runtime_error &e)
        {
            std::fprintf(stderr, "[omni_aim] %s，保留双路检测，暂停解算\n", e.what());
            return;
        }
        worker_ = std::thread(&Receiver::receive, this);
    }

    ~Receiver()
    {
        stop_ = true;
        if (worker_.joinable())
            worker_.join();
    }

    Exposure at(Time t) const
    {
        if (!enabled_)
            return {0, 0, -1, true}; // 仅显式留空串口时使用静态零姿态
        if (!gimbal_)
            return {};
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = Clock::now();
        const auto a = gimbal_->attitude_at(t);
        const bool usable = valid(a) && valid(gimbal_->attitude_at(now));
        return {a.yaw, a.pitch, gap_ms(a), usable};
    }

    Feedback latest() const
    {
        Feedback rx;
        rx.enabled = enabled_;
        if (!gimbal_)
            return rx;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto a = gimbal_->attitude_at(Clock::now());
        rx.valid = valid(a);
        rx.age_ms = gap_ms(a);
        rx.yaw = a.yaw;
        rx.pitch = a.pitch;
        rx.yaw_vel = gimbal_->yaw_vel();
        rx.pitch_vel = gimbal_->pitch_vel();
        rx.bullet_speed = gimbal_->bullet_speed();
        return rx;
    }

  private:
    static double gap_ms(const vision::Gimbal::Attitude &a)
    {
        return a.sample_gap_s < 0 ? -1 : a.sample_gap_s * 1000;
    }

    bool valid(const vision::Gimbal::Attitude &a) const
    {
        return a.sample_gap_s >= 0 && gap_ms(a) <= max_age_ms_ && std::isfinite(a.yaw) &&
               std::isfinite(a.pitch);
    }

    void receive()
    {
        while (!stop_)
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                gimbal_->read();
            }
            std::this_thread::sleep_for(Ms(1));
        }
    }

    int max_age_ms_;
    bool enabled_;
    std::optional<vision::Gimbal> gimbal_;
    mutable std::mutex mutex_;
    std::atomic_bool stop_{false};
    std::thread worker_;
};
} // namespace omni
