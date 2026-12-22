// 直接输入世界系观测，不需要相机、串口或网络模型。
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "aimer.hpp"
#include "tracker.hpp"

namespace
{
using namespace vision;
using namespace std::chrono_literals;
using Time = std::chrono::steady_clock::time_point;

void check(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

// 独立于 Target::armor 生成真值。世界系 y 向下。
Armor plate(double angle = pi, double radius = 0.2, double y = 0)
{
    Armor a;
    a.solved = true;
    a.xyz = {radius * std::sin(angle), y, 3.2 + radius * std::cos(angle)};
    a.yaw = std::remainder(angle, 2 * pi);
    return a;
}

void check_geometry(const std::string &path)
{
    Tracker tracker(path);
    const double theta = 135 * deg2rad;
    const Armor even = plate(theta, 0.24, 0.04);
    const Armor odd = plate(theta + pi / 2, 0.28, -0.04);
    tracker.track({even}, Time{});
    std::optional<Target> result;
    for (int k = 1; k <= 400; ++k)
    {
        // 两块板同时可见，检测顺序交替，重复框不得多次计入更新。
        const auto frame =
            k % 2 ? std::vector<Armor>{even, odd, odd} : std::vector<Armor>{odd, even};
        result = tracker.track(frame, Time{} + k * 6ms);
        check(result.has_value(), "双板跟踪中断");
    }
    check(result->state == TrackState::Tracking &&
              (result->center - Eigen::Vector3d(0, 0, 3.2)).norm() < 0.002,
          "高低板圆心漂移");
    check(std::abs(result->radii[0] - 0.24) < 0.003 && std::abs(result->radii[1] - 0.28) < 0.003 &&
              std::abs(result->dy + 0.08) < 0.003,
          "两组半径和有符号高度差未收敛");
    check(result->quality.geometry_ready && result->quality.rotation_ready &&
              result->quality.observed, "双板收敛后几何或旋转质量异常");
    check(std::abs(result->theta - theta) < 0.005, "参考板编号改变");
    for (int i = 0; i < 4; ++i)
    {
        const Armor truth = plate(theta + i * pi / 2, i % 2 ? 0.28 : 0.24, i % 2 ? -0.04 : 0.04);
        check((result->armor(0, i) - truth.xyz).norm() < 0.005, "装甲板重建错误");
    }

    result->omega = -4;
    result->acceleration = {0.5, -0.3, 0.1};
    result->alpha = 3.5;
    result->velocity = {0.3, -0.1, 0.7};
    for (int i = 0; i < 4; ++i)
    {
        constexpr double dt = 1e-5;
        const Eigen::Vector3d v =
            (result->armor(0.1 + dt, i) - result->armor(0.1 - dt, i)) / (2 * dt);
        check(v.isApprox(result->armor_velocity(0.1, i), 1e-7), "装甲板速度与位置导数不一致");
    }
}

void check_switch(const std::string &path, double radius_m)
{
    Tracker tracker(path);
    const double start = 135 * deg2rad;
    for (int k = 0; k < 200; ++k)
        tracker.track({plate(start, radius_m)}, Time{} + k * 6ms);
    Armor adjacent = plate(start + pi / 2, radius_m);
    adjacent.yaw += 10 * deg2rad;
    const auto t = tracker.track({adjacent}, Time{} + 1200ms);
    check(t && t->state == TrackState::Tracking, "相邻板未通过关联");
    check(std::abs(t->theta - start) < 2 * deg2rad, "换板时测量误差直接写入参考角");
    check((t->armor(0, 1) - adjacent.xyz).norm() < 0.015, "换板后编号错误");

    Tracker rotating(path);
    for (int k = 0; k < 1100; ++k)
    {
        const double theta = pi + 5 * k * 0.006;
        const int i = static_cast<int>(std::round((pi - theta) / (pi / 2)));
        const auto a = plate(theta + i * pi / 2, i % 2 ? 0.2 : 0.28, i % 2 ? 0.04 : -0.04);
        const auto result = rotating.track({a}, Time{} + k * 6ms);
        check(result.has_value(), "旋转中断");
        if (k < 600)
            continue;
        check(result->state == TrackState::Tracking && std::abs(result->theta - theta) < 0.02 &&
                  std::abs(result->omega - 5) < 0.05,
              "跨 ±π 或换板时相位、角速度不连续");
        check(std::abs(result->radii[0] - 0.28) < 0.01 && std::abs(result->radii[1] - 0.2) < 0.01 &&
                  std::abs(result->dy - 0.08) < 0.01,
              "单板轮换时长短半径或高低板颠倒");
    }
}

void check_alternatives(const std::string &path, int frames)
{
    Tracker tracker(path);
    Time t{};
    Armor mirrored = plate();
    mirrored.yaw += 60 * deg2rad;
    tracker.track({mirrored}, t += 6ms);
    Armor correct = plate();
    correct.has_alternative = true;
    correct.alternative = mirrored;
    for (int k = 1; k <= frames; ++k)
    {
        const auto x = tracker.track({correct}, t += 6ms);
        const auto state = k == frames ? TrackState::Tracking : TrackState::Detecting;
        check(x && x->state == state && std::abs(x->theta - pi) < 1e-6,
              "首帧镜像被备选解持续强化或没有重新确认");
    }
    Armor a = plate();
    a.has_alternative = true;
    a.alternative = a;
    a.yaw += 45 * deg2rad;
    const auto recovered = tracker.track({a}, t += 6ms);
    check(recovered && recovered->state == TrackState::Tracking &&
              tracker.stats().alternatives == 1, "未利用备选解消歧");
    a = plate();
    a.has_alternative = true;
    a.alternative = plate(pi / 2);
    tracker.track({a, a}, t += 6ms);
    check(tracker.stats().accepted == 1 && tracker.stats().duplicate == 1 &&
              tracker.stats().alternatives == 0, "同一检测的双解更新了两块板");
    a.yaw += 45 * deg2rad;
    a.alternative.covariance(1, 1) = -1;
    const auto missed = tracker.track({a}, t += 6ms);
    check(missed && missed->state == TrackState::TempLost, "无效备选解参与更新");
}

void check_gates(const std::string &path)
{
    Tracker tracker(path);
    Time t{};
    for (int k = 0; k < 100; ++k)
        tracker.track({plate()}, t += 6ms);
    Armor outlier = plate();
    outlier.yaw += 32 * deg2rad;
    tracker.track({outlier}, t += 6ms);
    check(tracker.stats().rejected_nis == 1, "角度门内的异常创新未被拒绝");

    Armor uncertain = plate(), precise = plate();
    uncertain.covariance.setIdentity();
    precise.xyz.x() += 0.01;
    const auto selected = tracker.track({uncertain, precise}, t += 6ms);
    check(selected && selected->armor(0).x() > 0 && tracker.stats().duplicate == 1,
          "高方差重复框抢占精确观测");
    uncertain.xyz.x() += 0.25;
    tracker.track({uncertain}, t += 6ms);
    check(tracker.stats().distance == 1, "深度放宽导致横向误关联");
    uncertain.xyz = plate().xyz;
    uncertain.xyz.z() += 0.6;
    tracker.track({uncertain}, t += 6ms);
    check(tracker.stats().distance == 1, "大方差绕过绝对距离上限");
}

void check_lifecycle(const std::string &path, int frames, Time::duration timeout)
{
    Tracker tracker(path);
    const Armor a = plate();
    Time t{};
    check(!tracker.track({}, t), "空输入建轨");
    const auto first = tracker.track({a}, t += 6ms);
    check(first && first->state == TrackState::Detecting, "首帧未经确认");
    check(!tracker.track({}, t += 6ms), "未确认的轨迹被续跟");
    for (int n = 1; n <= frames; ++n)
    {
        const auto x = tracker.track({a, a}, t += 6ms);
        const auto expected = n < frames ? TrackState::Detecting : TrackState::Tracking;
        check(x && x->state == expected, "连续帧计数错误");
    }

    Armor high = a, angle = a, invalid = a, other = a, broken = a, dead = a;
    high.xyz.y() += 1;
    angle.yaw += 45 * deg2rad;
    invalid.xyz.z() = std::numeric_limits<double>::quiet_NaN();
    other.unit = 1;
    dead.alive = false;
    broken.covariance(0, 0) = -1;
    const auto missing =
        tracker.track({high, angle, invalid, other, broken, dead, Armor{}}, t + 6ms);
    check(missing && missing->state == TrackState::TempLost &&
              std::abs(missing->unseen_s - 0.006) < 1e-9 && missing->velocity.norm() < 1e-6,
          "异常观测污染状态或刷新时间");
    const auto &stats = tracker.stats();
    check(stats.invalid == 4 && stats.wrong_unit == 1 && stats.distance == 1 && stats.angle == 1 &&
              stats.accepted == 0, "关联拒绝原因统计错误");
    const auto last = tracker.track({}, t + timeout);
    check(stats.invalid == 0 && stats.distance == 0, "拒绝统计未按帧清零");
    check(last && last->state == TrackState::TempLost, "提前超时");
    check(!tracker.track({}, t + timeout + 1ms), "超时未丢失");

    t += timeout + 10ms;
    for (int n = 0; n < frames; ++n)
        tracker.track({a}, t += 6ms);
    Armor shifted = a;
    shifted.xyz.x() += 0.1;
    const auto reset = tracker.track({shifted}, t += timeout + 1ms);
    check(reset && reset->state == TrackState::Detecting && reset->velocity.isZero() &&
              (reset->armor(0) - shifted.xyz).norm() < 1e-8,
          "长时间断帧仍沿用旧状态");
    check(!tracker.track({a}, t), "重复时间戳计入确认");
    tracker.track({a}, t += 6ms);
    check(!tracker.track({a}, t - 1ms), "倒序帧参与预测");
}

void check_recovery(const std::string &path, int frames, Time::duration gap)
{
    Tracker tracker(path);
    Time t{};
    std::optional<Target> target;
    for (int k = 0; k < 200; ++k)
        target = tracker.track({plate()}, t += 6ms);
    check(target && !target->quality.geometry_ready && target->quality.rotation_ready,
          "静止单板不应确定两组半径及高度差");
    target = tracker.track({plate()}, t += gap);
    check(target && target->state == TrackState::Tracking, "重确认边界提前触发");
    const auto missed = tracker.track({}, t + 6ms);
    check(missed && !missed->quality.observed && missed->quality.nis == 0,
          "纯预测帧显示为新观测");
    target = tracker.track({plate()}, t += gap + 1ms);
    check(target && target->state == TrackState::Detecting && target->quality.rotation_ready,
          "较长遮挡后未保留估计并重新确认");
    for (int k = 1; k < frames; ++k)
        target = tracker.track({plate()}, t += 6ms);
    check(target && target->state == TrackState::Tracking, "重新确认帧数错误");

    // 独立检查短遮挡。先消除长间隔对预测协方差的影响。
    for (int k = 0; k < 200; ++k)
        tracker.track({plate()}, t += 6ms);
    tracker.track({}, t += 6ms);
    Armor suspect = plate();
    suspect.yaw += 19 * deg2rad;
    target = tracker.track({suspect}, t += 6ms);
    check(target && target->state == TrackState::Detecting && target->quality.observed,
          "短时丢失后大创新观测未重新确认");
}

void check_fire(const std::string &path, int frames, double speed, double delay_ms,
                Time::duration max_gap)
{
    Tracker tracker(path);
    Aimer aimer(path);
    Time t{};
    Command cmd;
    const auto step = [&](bool observed, Time::duration dt = 6ms)
    {
        t += dt;
        const auto x =
            tracker.track(observed ? std::vector<Armor>{plate()} : std::vector<Armor>{}, t);
        cmd = aimer.aim(x, speed, cmd.yaw, cmd.pitch, t);
        return x;
    };
    step(true);
    for (int k = 0; k < 25; ++k)
    {
        step(false);
        check(!cmd.shoot && cmd.aim_s == 0, "单次观测后漏检触发开火");
    }
    for (int k = 0; k < frames; ++k)
    {
        step(true);
        check(cmd.aim_s == 0, "确认期间提前计时");
    }
    // 帧间隔上限可能超过 Tracker 的重确认时间。固定已确认目标，独立检查 Aimer 边界。
    const auto stable = step(true);
    check(stable && stable->state == TrackState::Tracking, "静止目标未确认");
    Aimer isolated(path);
    const auto at = [&](Time stamp)
    { return isolated.aim(stable, speed, cmd.yaw, cmd.pitch, stamp); };
    at(t);
    const auto boundary = at(t + max_gap);
    check(boundary.aim_s == std::chrono::duration<double>(max_gap).count(),
          "帧间隔恰好达上限时误清零");
    const auto reset = at(t + max_gap * 2 + 1us);
    check(!reset.shoot && reset.aim_s == 0, "短时断帧后沿用了部分对准时间");
    // 重新建立对准起点，继续检查整条链路。
    step(false);
    step(true);
    for (int k = 1; k <= std::ceil(delay_ms / 6); ++k)
    {
        step(true);
        if (k * 6 < delay_ms)
            check(!cmd.shoot, "未满连续对准时间提前开火");
    }
    check(cmd.shoot, "有效连续观测无法通过开火门");
    for (int k = 0; k < 10; ++k)
    {
        const auto x = step(false);
        check(x && x->state == TrackState::TempLost && !cmd.shoot && cmd.aim_s == 0,
              "纯预测期间没有立即停火并清零");
    }
    const auto recovered = step(true);
    check(recovered && recovered->state == TrackState::Tracking && cmd.aim_s == 0 && !cmd.shoot,
          "重捕首帧沿用旧计时");
    for (int k = 0; k < std::ceil(delay_ms / 6); ++k)
        step(true);
    check(cmd.shoot, "重捕后无法重新计时");
    step(true, max_gap + 1us);
    check(!cmd.shoot && cmd.aim_s == 0, "断帧恢复后沿用上次开火状态");
    const auto restarted = step(true, 500ms);
    check(restarted && restarted->state == TrackState::Detecting && !cmd.shoot && cmd.aim_s == 0,
          "长时间断帧后没有重新确认");
    step(true, 0ms);
    check(!cmd.control && !cmd.shoot && cmd.aim_s == 0, "重复帧未清除指令");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
        return 1;
    const auto config = YAML::LoadFile(argv[1]);
    const int frames = config["track_confirm_frames"].as<int>();
    check_geometry(argv[1]);
    check_switch(argv[1], config["armor_radius"].as<double>() / 1000);
    check_alternatives(argv[1], frames);
    check_gates(argv[1]);
    const std::chrono::duration<double, std::milli> timeout(
        config["track_max_lost_ms"].as<double>());
    const std::chrono::duration<double, std::milli> reconfirm(
        config["track_reconfirm_ms"].as<double>());
    check_recovery(argv[1], frames, std::chrono::round<Time::duration>(reconfirm));
    check_lifecycle(argv[1], frames, std::chrono::round<Time::duration>(timeout));
    const std::chrono::duration<double, std::milli> max_gap(
        config["fire_max_frame_gap_ms"].as<double>());
    check_fire(argv[1], frames, config["bullet_speed"].as<double>(),
               config["fire_delay_ms"].as<double>(), std::chrono::round<Time::duration>(max_gap));
}
