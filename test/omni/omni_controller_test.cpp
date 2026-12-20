// 使用合成时钟，所有等待均由生产配置推导。
#include <algorithm>

#include "../../apps/omni_controller.hpp"

namespace
{
using namespace omni;
using namespace std::chrono_literals;
using vision::TrackState;

void check(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

struct Replay
{
    OmniController controller;
    Time now{};
    Ms age, cooldown, request, turn, cancel, simulated, human;

    explicit Replay(const std::string &path, bool manual = false) : controller(path, manual)
    {
        const auto config = YAML::LoadFile(path);
        const auto cfg = config["omni_control"];
        age = Ms(config["omni_view"]["max_age_ms"].as<int>());
        cooldown = Ms(cfg["cooldown_ms"].as<int>());
        request = Ms(cfg["request_timeout_ms"].as<int>());
        turn = Ms(cfg["turn_timeout_ms"].as<int>());
        cancel = Ms(cfg["cancel_timeout_ms"].as<int>());
        human = Ms(cfg["manual_timeout_ms"].as<int>());
        simulated = Ms(cfg["simulated_turn_ms"].as<int>());
    }

    TurnInfo info() const { return controller.snapshot(now); }

    void frame(bool front, bool rear, TrackState state = TrackState::Lost)
    {
        now += 1ms;
        controller.front(now, front, state, now);
        controller.rear(now, rear, now);
    }

    void wait(Ms duration)
    {
        const Time end = now + duration;
        while (now < end)
        {
            now = std::min(end, now + age);
            controller.front(now, false, TrackState::Lost, now);
        }
    }

    void request_turn()
    {
        const auto id = info().id;
        for (int i = 0; i < controller.monitor().required(); ++i)
        {
            check(info().state == TurnState::Idle, "后视确认不足就发起任务");
            frame(false, true);
        }
        check(info().state == TurnState::Requested && info().id == id + 1, "未发起唯一任务");
    }

    void reply(TurnReply event) { controller.reply(info().id, event, now); }
};

void priority(const std::string &path)
{
    Replay r(path);
    for (int i = 0; i <= r.controller.monitor().required(); ++i)
    {
        r.frame(true, true);
        r.frame(false, true, TrackState::TempLost);
    }
    check(r.info().id == 0, "前方有框或短时丢失时发起转向");
    r.request_turn();
    r.frame(true, false);
    r.reply(TurnReply::Started);
    check(r.info().state == TurnState::Cancelling, "等待开始回执时未抢占");
    r.reply(TurnReply::Stopped);
    r.wait(r.cooldown);
    r.request_turn();
    r.reply(TurnReply::Started);
    r.controller.reply(r.info().id - 1, TurnReply::Completed, r.now);
    r.frame(false, false);
    r.frame(false, true);
    check(r.info().state == TurnState::Turning && r.info().id == 2, "丢框、重检或旧回执改变任务");
    r.frame(true, true); // Detector 有框，PnP 失败，Tracker 仍为 Lost
    r.frame(false, false);
    r.reply(TurnReply::Completed);
    check(r.info().state == TurnState::Cancelling && r.info().interrupts == 2,
          "单帧抢占被后续空帧或完成回执覆盖");
    r.reply(TurnReply::Stopped);
    check(r.info().completed == 0 && r.info().state == TurnState::Idle, "取消误记为完成");
}

void simulation(const std::string &path)
{
    Replay r(path);
    r.request_turn();
    r.controller.simulate(r.info(), r.now);
    check(r.info().state == TurnState::Turning, "未模拟开始");
    r.wait(r.simulated);
    r.controller.simulate(r.info(), r.now);
    check(r.info().completed == 1 && r.info().state == TurnState::Idle, "双路无框未完成转向");
    const auto end = r.now;
    if (r.cooldown > 1ms)
    {
        r.frame(true, true);
        check(r.controller.monitor().status(r.now) == Status::FrontBusy, "冷却阻断前视");
        r.wait(r.cooldown - 1ms);
    }
    else
        r.wait(r.cooldown);
    r.controller.rear(end + r.cooldown - 1ms, true, r.now);
    check(r.controller.monitor().hits() == 0, "迟到的冷却期帧参与确认");
    r.request_turn();
    r.frame(true, false);
    r.controller.simulate(r.info(), r.now);
    check(r.info().state == TurnState::Idle && r.info().interrupts == 1, "模拟取消未释放任务");
}

void faults(const std::string &path)
{
    for (auto phase : {TurnState::Requested, TurnState::Turning, TurnState::Cancelling})
    {
        Replay r(path);
        r.request_turn();
        if (phase != TurnState::Requested)
            r.reply(TurnReply::Started);
        if (phase == TurnState::Cancelling)
            r.frame(true, false);
        r.wait(phase == TurnState::Requested ? r.request
               : phase == TurnState::Turning ? r.turn
                                             : r.cancel);
        r.reply(TurnReply::Completed);
        check(r.info().state == TurnState::Fault && r.info().timeouts == 1, "超时未锁定异常");
        r.reply(TurnReply::Stopped);
        check(r.info().state == TurnState::Idle, "停止确认未恢复");
    }
    Replay r(path, true);
    r.request_turn();
    r.wait(r.human - 1ms);
    check(r.info().state == TurnState::Requested, "手动模式未保留操作时间");
    r.reply(TurnReply::Started);
    r.now += r.age + 1ms;
    r.controller.tick(r.now);
    r.reply(TurnReply::Stopped);
    check(r.info().state == TurnState::Fault, "前视断流时未保持异常");
    r.frame(false, false);
    r.reply(TurnReply::Stopped);
    check(r.info().state == TurnState::Idle, "前视恢复后未释放任务");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
        return 1;
    priority(argv[1]);
    simulation(argv[1]);
    faults(argv[1]);
}
