// 双 yaw 坐标系回归，假设大小 yaw 同轴。仅在内存中检查指令，不连接硬件。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "aimer.hpp"
#include "solver.hpp"
#include "tracker.hpp"

namespace
{
using namespace vision;
using namespace std::chrono_literals;

constexpr auto period = 6ms;
constexpr int frames = 160; // 到限位、接管、停止后观察各 960 ms
constexpr double dt = std::chrono::duration<double>(period).count();
constexpr double duration_s = frames * dt;
using Errors = std::array<double, 2 * frames + 1>; // 接管起到停止后观察结束，保留符号

struct Scenario
{
    double limit, rate, distance, bullet_speed, latency;
};

// 独立生成场地系中的圆心和板面法线。平移改变视线角，同向等速转动抵消相对自转。
void check_omega(const std::string &path, const Scenario &p, double radius, double spin,
                 double reference_rate, double lateral_speed, bool follow_plate = false)
{
    Solver field(path), local(path);
    Tracker tracker(path);
    const double initial_yaw = reference_rate == 0 ? 0 : p.limit;
    const Eigen::Vector3d forward = direction_of(initial_yaw, 0);
    const Eigen::Vector3d right = direction_of(initial_yaw + pi / 2, 0);
    for (int k = 0; k <= frames; ++k)
    {
        const double t = k * dt;
        const Eigen::Vector3d center = (p.distance + radius) * forward + lateral_speed * t * right;
        const double plate_yaw = initial_yaw + pi + spin * t;
        const Eigen::Vector3d plate = center + radius * direction_of(plate_yaw, 0);

        // 跟随时让小 yaw 始终指向板心，验证视线转动不会混入板面自转。
        const double big_yaw = reference_rate * t;
        const double small_yaw = follow_plate ? angles_of(plate).x() - big_yaw : initial_yaw;
        field.set_attitude(big_yaw + small_yaw, 0);
        local.set_attitude(small_yaw, 0);
        Armor armor;
        armor.corners = field.project(plate, plate_yaw);
        local.solve(armor);
        if (follow_plate)
        {
            const double yaw_error = std::remainder(armor.yaw - plate_yaw + big_yaw, 2 * pi);
            if (!armor.solved || !(std::abs(yaw_error) < 1e-4))
                throw std::runtime_error("小 yaw 跟随时板面朝向补偿错误");
        }

        const auto stamp = std::chrono::steady_clock::time_point{} + k * period;
        const auto target = tracker.track({armor}, stamp);
        if (!target || !target->quality.observed)
            throw std::runtime_error("角速度回放丢失观测");
        if (k != frames)
            continue;

        // 仅在末帧检查转速，给滤波器留出收敛时间。
        const double expected = spin - reference_rate;
        const double bearing_change =
            std::remainder(angles_of(plate).x() - big_yaw - initial_yaw, 2 * pi);
        std::printf("%s spin %+.3f frame %+.3f rad/s, lateral %.2f m/s, "
                    "bearing change %+.2f deg, omega %+.4f expected %+.3f rad/s\n",
                    follow_plate ? "follow" : "fixed", spin, reference_rate, lateral_speed,
                    bearing_change * rad2deg, target->omega, expected);
        if (target->state != TrackState::Tracking || !(std::abs(target->omega - expected) < 0.02))
            throw std::runtime_error("omega 与局部世界系中参考板的径向角变化率不符");
    }
}

// 大 yaw 只在小 yaw 到达限位后转动。保持和回摆是两种假设，均不反馈指令到仿真。
Errors replay(const std::string &path, const Scenario &p, int side, bool retract)
{
    Solver field(path), local(path);
    Tracker tracker(path);
    Aimer aimer(path);
    const double limit = side * p.limit;
    const double rate = side * p.rate;
    const Eigen::Vector3d board = p.distance * direction_of(limit, 0);
    const auto big_at = [&](double t) { return rate * std::clamp(t, 0.0, duration_s); };
    Errors errors{};
    for (int k = -frames; k <= 2 * frames; ++k)
    {
        const auto stamp = std::chrono::steady_clock::time_point{} + (k + frames) * period;
        const double t = k * dt;
        const double big = big_at(t);
        const double small = k < 0 ? limit + rate * t : limit - (retract ? big : 0);

        // 场地航向仅用于生成像素。只把小 yaw 传给实际解算器。
        field.set_attitude(big + small, 0);
        Armor a;
        a.corners = field.project(board, pi + limit);
        local.set_attitude(small, 0);
        local.solve(a);
        const double bearing = limit - big;
        const Eigen::Vector3d expected(p.distance * std::sin(bearing), 0,
                                       p.distance * std::cos(bearing));
        const double yaw_error = std::remainder(a.yaw - (pi + bearing), 2 * pi);
        if (!(a.solved && (a.xyz - expected).norm() < 1e-4 && std::abs(yaw_error) < 1e-4))
            throw std::runtime_error("小 yaw 零位下的板心或法线方向错误");

        const auto target = tracker.track({a}, stamp);
        if (!target || !target->quality.observed || (k >= 0 && target->state != TrackState::Tracking))
            throw std::runtime_error("接管过程中丢失静止板");
        const auto cmd = aimer.aim(target, p.bullet_speed, small, 0, stamp);
        if (!cmd.control || !std::isfinite(cmd.yaw))
            throw std::runtime_error("局部坐标系下未生成有效角度");

        // 到位时的场地方向已知。比较两条回放，不把现有外推偏差固化为期望值。
        // 有安装角或偏心时，关节 yaw 与瞄准点方位不同。
        const double aim_yaw = angles_of(aimer.aim_point(cmd)).x();
        const double error = std::remainder(aim_yaw + big_at(t + p.latency) - limit, 2 * pi);
        if (k >= 0)
            errors[k] = error;
        if (k == -frames / 2 || k == 0 || k == frames / 2 || k == frames ||
            k == frames + 20 || k == 2 * frames)
            std::printf("limit %+.1f deg %-7s t %4d ms  speed %.3f m/s  omega %+.3f rad/s  "
                        "yaw error %+.3f deg\n", limit * rad2deg, retract ? "retract" : "hold",
                        static_cast<int>(k * period.count()), target->armor_velocity(0).norm(),
                        target->omega, error * rad2deg);

        // 各阶段末帧仍按此前的转速检查，给接管和停止后的滤波器留出收敛时间。
        if (k == 0 || k == frames || k == 2 * frames)
        {
            const double omega = k == frames ? -rate : 0;
            const Eigen::Vector3d v(expected.z() * omega, 0, -expected.x() * omega);
            if (!(std::abs(target->omega - omega) < 0.02 &&
                  (target->armor_velocity(0) - v).norm() < 0.05))
                throw std::runtime_error("板心速度或角速度与参考系转动不符");
            if (k != frames && std::abs(std::remainder(aim_yaw - bearing, 2 * pi)) > 0.002)
                throw std::runtime_error("大 yaw 静止后指令未恢复到静止板方向");
        }
    }
    return errors;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 3)
        return 1;
    const auto config = YAML::LoadFile(argv[1]);
    const auto fixture = YAML::LoadFile(argv[2])["yaw_frame"];
    const Scenario p{fixture["small_limit_deg"].as<double>() * deg2rad,
                     fixture["big_rate_rad_s"].as<double>(),
                     fixture["board_distance_m"].as<double>(),
                     config["bullet_speed"].as<double>(),
                     config["latency_ms"].as<double>() / 1000};
    for (double v : {p.limit, p.rate, p.distance, p.bullet_speed, p.latency})
        if (!std::isfinite(v))
            throw std::runtime_error("双 yaw 回放参数必须有限");
    if (p.distance <= 0 || p.rate <= 0 || p.rate * duration_s > p.limit ||
        p.bullet_speed <= 0 || p.latency < 0)
        throw std::runtime_error("双 yaw 回放参数越界");
    const double radius = config["armor_radius"].as<double>() / 1000;
    check_omega(argv[1], p, radius, 0, 0, 0.5);
    check_omega(argv[1], p, radius, p.rate, 0, 0);
    check_omega(argv[1], p, radius, p.rate, p.rate, 0);
    check_omega(argv[1], p, radius, -p.rate, p.rate, 0);
    for (int side : {-1, 1})
    {
        check_omega(argv[1], p, radius, side * p.rate, 0, 0, true);
        const auto held = replay(argv[1], p, side, false);
        const auto retracted = replay(argv[1], p, side, true);
        // 两条回放的视角和解算协方差不同，允许滤波后的指令相差 0.1°。
        for (size_t k = 0; k < held.size(); ++k)
            if (std::abs(std::remainder(held[k] - retracted[k], 2 * pi)) > 0.1 * deg2rad)
                throw std::runtime_error("小 yaw 动作改变了同一局部轨迹的指令偏差");
    }
}
