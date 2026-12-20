#pragma once

#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "target.hpp"

namespace omni
{
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Ms = std::chrono::milliseconds;

enum class Status
{
    FrontUnavailable,
    FrontBusy,
    RearUnavailable,
    Empty,
    Checking,
    RearCandidate
};

// 两路按各自曝光中点更新。计数表示连续有框，不保证是同一辆车。
class Monitor
{
  public:
    explicit Monitor(const std::string &path)
    {
        const auto cfg = YAML::LoadFile(path)["omni_view"];
        max_age_ = Ms(cfg["max_age_ms"].as<int>());
        max_gap_ = Ms(cfg["rear_max_gap_ms"].as<int>());
        required_ = cfg["rear_confirm_frames"].as<int>();
        if (max_gap_.count() <= 0 || max_gap_ > max_age_ || required_ < 1)
            throw std::invalid_argument(
                "omni_view 要求 0 < rear_max_gap_ms <= max_age_ms 且确认帧数为正");
    }

    void front(Time t, bool detected, vision::TrackState state)
    {
        // 保留最后一次有效曝光时刻，连续重复或倒序的帧不能重新参与判断。
        front_valid_ = !front_ || t > *front_;
        if (!front_valid_)
        {
            empty_since_.reset();
            hits_ = 0;
            return;
        }
        if (!front_ || t - *front_ > max_age_)
            empty_since_.reset();
        front_ = t;
        if (detected || state != vision::TrackState::Lost)
        {
            empty_since_.reset();
            hits_ = 0;
        }
        else if (!empty_since_)
        {
            empty_since_ = t;
            hits_ = 0;
        }
    }

    // 任务结束前和冷却期内曝光的帧即使迟到，也不能用于下一次确认。
    void reset_rear(Time resume)
    {
        hits_ = 0;
        resume_ = resume;
    }

    void rear(Time t, bool detected)
    {
        rear_valid_ = !rear_ || t > *rear_;
        if (!rear_valid_)
        {
            hits_ = 0;
            return;
        }
        if (!rear_ || t - *rear_ > max_gap_)
            hits_ = 0;
        rear_ = t;
        if ((resume_ && t < *resume_) || !detected || !front_ || !empty_since_ ||
            t < *empty_since_ || t - *front_ > max_age_)
            hits_ = 0;
        else if (hits_ < required_)
            ++hits_;
    }

    bool front_fresh(Time now) const
    {
        return front_valid_ && *front_ <= now && now - *front_ <= max_age_;
    }

    bool rear_fresh(Time now) const
    {
        return rear_valid_ && *rear_ <= now && now - *rear_ <= max_age_;
    }

    Status status(Time now) const
    {
        if (!front_fresh(now))
            return Status::FrontUnavailable;
        if (!empty_since_)
            return Status::FrontBusy;
        if (!rear_fresh(now))
            return Status::RearUnavailable;
        if (hits_ == 0)
            return Status::Empty;
        return hits_ >= required_ ? Status::RearCandidate : Status::Checking;
    }

    int hits() const { return hits_; }
    int required() const { return required_; }

  private:
    Ms max_age_{}, max_gap_{};
    int required_ = 0, hits_ = 0;
    bool front_valid_ = false, rear_valid_ = false;
    std::optional<Time> front_, rear_, empty_since_, resume_;
};
} // namespace omni
