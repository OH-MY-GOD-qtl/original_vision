#pragma once

#include <cmath>
#include <cstdint>

#include "omni_view.hpp"

namespace omni
{
enum class TurnState
{
    Idle,
    Requested,
    Turning,
    Cancelling,
    Fault
};

enum class TurnReply
{
    Started,
    Completed,
    Stopped
};

struct TurnInfo
{
    TurnState state = TurnState::Idle;
    uint32_t id = 0, interrupts = 0, completed = 0, timeouts = 0;
    double angle = 0;
    Ms elapsed{}, cooldown{};
};

inline const char *turn_label(TurnState state)
{
    switch (state)
    {
    case TurnState::Idle:
        return "IDLE";
    case TurnState::Requested:
        return "REQUESTED";
    case TurnState::Turning:
        return "TURNING";
    case TurnState::Cancelling:
        return "CANCELLING";
    case TurnState::Fault:
        return "FAULT / STOP";
    }
    return "UNKNOWN";
}

// 所有事件由调用方串行提交。曝光时刻用于帧有效性，处理时刻用于任务计时。
class OmniController
{
  public:
    explicit OmniController(const std::string &path, bool manual = false) : monitor_(path)
    {
        const auto cfg = YAML::LoadFile(path)["omni_control"];
        info_.angle = cfg["turn_angle_deg"].as<double>();
        request_ = Ms(cfg["request_timeout_ms"].as<int>());
        turn_ = Ms(cfg["turn_timeout_ms"].as<int>());
        cancel_ = Ms(cfg["cancel_timeout_ms"].as<int>());
        cooldown_ = Ms(cfg["cooldown_ms"].as<int>());
        simulated_ = Ms(cfg["simulated_turn_ms"].as<int>());
        const Ms human(cfg["manual_timeout_ms"].as<int>());
        if (!std::isfinite(info_.angle) || info_.angle <= 0 || info_.angle > 180 ||
            request_ <= Ms::zero() || cancel_ <= Ms::zero() || simulated_ <= Ms::zero() ||
            turn_ <= simulated_ || cooldown_ < Ms::zero() || human <= Ms::zero())
            throw std::invalid_argument("omni_control 角度、超时或模拟时长无效");
        if (manual)
            request_ = turn_ = cancel_ = human;
    }

    const Monitor &monitor() const { return monitor_; }

    TurnInfo snapshot(Time now) const
    {
        auto result = info_;
        if (info_.state != TurnState::Idle)
            result.elapsed = std::chrono::duration_cast<Ms>(now - started_);
        if (now < resume_)
            result.cooldown = std::chrono::ceil<Ms>(resume_ - now);
        return result;
    }

    void front(Time exposure, bool detected, vision::TrackState state, Time now)
    {
        // 即使两路线程和显示都曾阻塞，恢复后的第一帧也不能掩盖前视断流。
        if (info_.state != TurnState::Idle && !monitor_.front_fresh(now))
            enter(TurnState::Fault, now);
        monitor_.front(exposure, detected, state);
        tick(now);
    }

    void rear(Time exposure, bool detected, Time now)
    {
        monitor_.rear(exposure, detected);
        tick(now);
    }

    void tick(Time now)
    {
        const auto view = monitor_.status(now);
        if (info_.state == TurnState::Idle)
        {
            if (view == Status::RearCandidate && now >= resume_)
            {
                ++info_.id;
                started_ = now;
                enter(TurnState::Requested, now);
            }
            return;
        }
        if (info_.state == TurnState::Fault)
            return;
        if (view == Status::FrontUnavailable)
        {
            enter(TurnState::Fault, now);
            return;
        }
        if (info_.state != TurnState::Cancelling && view == Status::FrontBusy)
        {
            ++info_.interrupts;
            enter(TurnState::Cancelling, now);
            return;
        }
        const Ms limit = info_.state == TurnState::Requested ? request_
                         : info_.state == TurnState::Turning ? turn_
                                                             : cancel_;
        if (now - entered_ >= limit)
        {
            ++info_.timeouts;
            enter(TurnState::Fault, now);
        }
    }

    void reply(uint32_t id, TurnReply event, Time now)
    {
        tick(now);
        if (id != info_.id)
            return;
        if (event == TurnReply::Started && info_.state == TurnState::Requested)
            enter(TurnState::Turning, now);
        else if (event == TurnReply::Completed && info_.state == TurnState::Turning)
        {
            ++info_.completed;
            finish(now);
        }
        else if (event == TurnReply::Stopped && monitor_.front_fresh(now) &&
                 (info_.state == TurnState::Cancelling || info_.state == TurnState::Fault))
            finish(now);
    }

    // 只读演示。保留至少一次采样机会显示请求、取消和异常状态。
    void simulate(const TurnInfo &previous, Time now)
    {
        tick(now);
        if (previous.id != info_.id || previous.state != info_.state)
            return;
        if (info_.state == TurnState::Requested)
            reply(info_.id, TurnReply::Started, now);
        else if (info_.state == TurnState::Turning && now - entered_ >= simulated_)
            reply(info_.id, TurnReply::Completed, now);
        else if (info_.state == TurnState::Cancelling || info_.state == TurnState::Fault)
            reply(info_.id, TurnReply::Stopped, now);
    }

  private:
    void enter(TurnState state, Time now)
    {
        info_.state = state;
        entered_ = now;
    }

    void finish(Time now)
    {
        resume_ = now + cooldown_;
        monitor_.reset_rear(resume_);
        enter(TurnState::Idle, now);
    }

    Monitor monitor_;
    TurnInfo info_;
    Ms request_, turn_, cancel_, cooldown_, simulated_;
    Time started_{}, entered_{}, resume_{};
};
} // namespace omni
