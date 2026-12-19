// 只用新旧 Tracker 共有的接口。同一组输入可以直接与旧版静态库对比。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "tracker.hpp"

namespace
{
using namespace vision;

struct Motion
{
    const char *name;
    double speed;
    double acceleration;
    double spin;
    double odd_radius;
    double dy;
    bool stop;
};

void replay(const std::string &config, const Motion &motion)
{
    Tracker tracker(config);
    const std::chrono::steady_clock::time_point start{};
    double pos_sq = 0, vel_sq = 0, lead_sq = 0, peak = 0, stop_peak = 0;
    int count = 0;
    const auto center = [&](double time)
    {
        const double t = motion.stop ? std::min(time, 2.0) : time;
        return Eigen::Vector3d(motion.speed * t + 0.5 * motion.acceleration * t * t, 0, 3.2);
    };

    for (int k = 0; k < 1000; ++k)
    {
        const double t = k * 0.006;
        const int i = static_cast<int>(std::round(-motion.spin * t / plate_spacing()));
        const double yaw = pi + motion.spin * t + i * plate_spacing();
        const double radius = i % 2 ? motion.odd_radius : 0.2;
        const double y = (i % 2 ? 0.5 : -0.5) * motion.dy;
        Armor a;
        a.solved = true;
        a.xyz = center(t) + Eigen::Vector3d(radius * std::sin(yaw), y, radius * std::cos(yaw));
        // 固定扰动序列，切换编译器和模型仍逐帧相同
        a.xyz += Eigen::Vector3d(0.003 * std::sin(1.7 * k), 0.002 * std::cos(0.4 * k),
                                 0.010 * std::sin(0.77 * k));
        a.yaw = std::remainder(yaw + 0.02 * std::sin(0.9 * k), 2 * pi);
        const auto target = tracker.track({a}, start + std::chrono::milliseconds(6 * k));
        if (!target || !target->center.allFinite() || !target->velocity.allFinite() ||
            !std::isfinite(target->theta) || !std::isfinite(target->omega))
            throw std::runtime_error("轨迹中断或状态非有限");
        if (k < 250)
            continue;

        const double vx = motion.stop && t >= 2 ? 0 : motion.speed + motion.acceleration * t;
        const double error = (target->center - center(t)).norm();
        pos_sq += error * error;
        vel_sq += (target->velocity - Eigen::Vector3d(vx, 0, 0)).squaredNorm();
        Eigen::Vector3d future = Eigen::Vector3d::Zero();
        for (int j = 0; j < Target::armor_count; ++j)
            future += target->armor(0.15, j) / Target::armor_count;
        lead_sq += (future - center(t + 0.15)).squaredNorm();
        peak = std::max(peak, error);
        if (motion.stop && t >= 2)
            stop_peak = std::max(stop_peak, std::abs(target->center.x() - center(t).x()));
        ++count;
    }
    const double pos = std::sqrt(pos_sq / count);
    const double vel = std::sqrt(vel_sq / count);
    const double lead = std::sqrt(lead_sq / count);
    std::printf(
        "%-10s center %.2f mm (peak %.2f)  v %.3f m/s  150ms center %.2f mm  stop %.2f mm\n",
        motion.name, pos * 1000, peak * 1000, vel, lead * 1000, stop_peak * 1000);
    if (pos > 0.015 || vel > 0.18 || lead > 0.035 || peak > 0.050 || stop_peak > 0.04)
        throw std::runtime_error("轨迹误差超限");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
        return 1;
    replay(argv[1], {"static", 0, 0, 0, 0.2, 0, false});
    replay(argv[1], {"linear", 0.5, 0, 0, 0.2, 0, false});
    replay(argv[1], {"accel", -0.9, 0.3, 0, 0.2, 0, false});
    replay(argv[1], {"stop", 1, 0, 0, 0.2, 0, true});
    replay(argv[1], {"spin", 0, 0, 5, 0.2, 0, false});
    replay(argv[1], {"unequal", 0, 0, 5, 0.28, 0.08, false});
    replay(argv[1], {"combined", 0.4, 0, -5, 0.28, -0.08, false});
}
