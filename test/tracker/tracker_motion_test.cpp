// 合成轨迹回归：启动、换板、周期变速与恢复、模型组合和 Adaptive 倍率。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include <yaml-cpp/yaml.h>

#include "tracker.hpp"
#include "tools/statistics.hpp"

namespace
{
using namespace vision;

constexpr double radius_m = 0.22; // 合成轨迹的偶数板半径，独立于滤波初值

struct Motion
{
    const char *name;
    double speed;
    double acceleration;
    double spin;
    double odd_delta; // 奇数板半径相对标称值的增量，m
    double dy;
    bool stop;
};

void replay(const YAML::Node &config, const Motion &motion)
{
    Tracker tracker(config);
    const std::chrono::steady_clock::time_point start{};
    double pos_sq = 0, vel_sq = 0, lead_sq = 0, peak = 0, stop_peak = 0;
    int count = 0, stable = 0, settled_ms = -1;
    double plate_sq = 0, future_sq = 0, startup_sq = 0;
    std::vector<double> innovations;
    const auto center = [&](double time)
    {
        const double t = motion.stop ? std::min(time, 2.0) : time;
        return Eigen::Vector3d(motion.speed * t + 0.5 * motion.acceleration * t * t, 0, 3.2);
    };

    const auto truth = [&](double t, int i) -> Eigen::Vector3d
    {
        const double yaw = pi + motion.spin * t + i * pi / 2;
        const double radius = radius_m + (i % 2 ? motion.odd_delta : 0);
        const double y = (i % 2 ? 0.5 : -0.5) * motion.dy;
        return center(t) + Eigen::Vector3d(radius * std::sin(yaw), y, radius * std::cos(yaw));
    };
    for (int k = 0; k < 1000; ++k)
    {
        const double t = k * 0.006;
        const int i = static_cast<int>(std::round(-motion.spin * t / plate_spacing()));
        const double yaw = pi + motion.spin * t + i * plate_spacing();
        Armor a;
        a.solved = true;
        a.xyz = truth(t, i);
        // 固定扰动序列，切换编译器和模型仍逐帧相同
        a.xyz += Eigen::Vector3d(0.003 * std::sin(1.7 * k), 0.002 * std::cos(0.4 * k),
                                 0.010 * std::sin(0.77 * k));
        a.yaw = std::remainder(yaw + 0.02 * std::sin(0.9 * k), 2 * pi);
        const auto target = tracker.track({a}, start + std::chrono::milliseconds(6 * k));
        if (!target || !target->center.allFinite() || !target->velocity.allFinite() ||
            !std::isfinite(target->theta) || !std::isfinite(target->omega))
            throw std::runtime_error("轨迹中断或状态非有限");
        double now = 0, ahead = 0, worst = 0;
        for (int j = 0; j < Target::armor_count; ++j)
        {
            const double error = (target->armor(0, j) - truth(t, j)).norm();
            now += error * error / Target::armor_count;
            worst = std::max(worst, error);
            ahead += (target->armor(0.15, j) - truth(t + 0.15, j)).squaredNorm() /
                     Target::armor_count;
        }
        if (!std::isfinite(ahead) || target->state == TrackState::TempLost)
            throw std::runtime_error("单板预测异常或连续观测被拒绝");
        stable = worst < 0.03 && target->state == TrackState::Tracking ? stable + 1 : 0;
        if (stable == 20 && settled_ms < 0)
            settled_ms = k * 6;
        if (k < 250)
        {
            startup_sq += now;
            continue;
        }
        plate_sq += now;
        future_sq += ahead;
        innovations.push_back(tracker.stats().max_nis);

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
    const double plate = std::sqrt(plate_sq / count);
    const double future_plate = std::sqrt(future_sq / count);
    const double nis95 = percentile(std::move(innovations), 95);
    std::printf("plate %.2f mm, +150ms %.2f mm, startup %.2f mm, settled %d ms, NIS P95 %.3f ",
                plate * 1000, future_plate * 1000, std::sqrt(startup_sq / 250) * 1000,
                settled_ms, nis95);
    std::printf(
        "%-10s center %.2f mm (peak %.2f)  v %.3f m/s  150ms center %.2f mm  stop %.2f mm\n",
        motion.name, pos * 1000, peak * 1000, vel, lead * 1000, stop_peak * 1000);
    if (plate > 0.016 || future_plate > 0.036 || std::sqrt(startup_sq / 250) > 0.05 ||
        settled_ms < 0 || settled_ms > 1500)
        throw std::runtime_error("单板重建、外推或启动收敛超限");
    if (pos > 0.015 || vel > 0.18 || lead > 0.035 || peak > 0.050 || stop_peak > 0.04)
        throw std::runtime_error("轨迹误差超限");
}
// 同兵种交叉且输入次序交替。交点附近两个观测接近，仍应沿原运动方向通过。
void check_crossing(const YAML::Node &config)
{
    Tracker tracker(config);
    std::mt19937 rng(24);
    std::chrono::steady_clock::time_point t{};
    double x = -0.8;
    for (int k = 0; k < 450; ++k)
    {
        const int dt = k > 100 && rng() % 20 == 0 ? 24 + rng() % 50 : 6;
        x += dt * 0.0005;
        t += std::chrono::milliseconds(dt);
        Armor a, b;
        a.solved = b.solved = true;
        a.yaw = b.yaw = pi;
        a.xyz = {x, 0, 3};
        b.xyz = {-x, 0, 3.02};
        if (k % 2)
            std::swap(a, b);
        const auto result = tracker.track({a, b}, t);
        if (!result || std::abs(result->armor(0).x() - x) > 0.03 ||
            (k > 50 && result->velocity.x() < 0.4))
            throw std::runtime_error("不等间隔同类交叉时丢失或串轨");
    }
}

// Tracker 在超过丢失时限时重建，留出 1 ms 避免恰好落在边界。
std::chrono::milliseconds reset_gap(const YAML::Node &config)
{
    const auto limit = std::chrono::duration<double, std::milli>(config["track_max_lost_ms"].as<double>());
    return std::chrono::duration_cast<std::chrono::milliseconds>(limit) + std::chrono::milliseconds(1);
}

// 同时施加水平加速度和角加速度，跨 ±π 并多次换板。
void check_acceleration(const YAML::Node &config, const std::string &model,
                        const std::string &rotation, const YAML::Node *legacy)
{
    Tracker tracker(config);
    std::optional<Tracker> reference;
    if (legacy)
        reference.emplace(*legacy);
    const bool follow = rotation == "follow";
    const int frames = follow ? 600 : 240;
    double initial_weight = 0, initial_angular = 0, max_change = 0;
    std::chrono::steady_clock::time_point start{};
    double sq = 0, min_weight = 1, max_weight = 0;
    for (int k = 0; k < frames; ++k)
    {
        const double t = k * 0.006;
        const double theta = pi + t * t;
        const int i = static_cast<int>(std::round((pi - theta) / (pi / 2)));
        const auto truth = [i](double s)
        {
            const double yaw = pi + s * s + i * pi / 2;
            return Eigen::Vector3d(0.4 * s * s + radius_m * std::sin(yaw), 0,
                                   3.2 + radius_m * std::cos(yaw));
        };
        Armor a;
        a.solved = true;
        a.xyz = truth(t);
        a.yaw = std::remainder(theta + i * pi / 2, 2 * pi);
        const auto time = start + std::chrono::milliseconds(6 * k);
        const auto x = tracker.track({a}, time);
        if (!x || !x->quality.observed || !x->acceleration.allFinite() ||
            !std::isfinite(x->alpha) || !std::isfinite(x->quality.ca_weight))
            throw std::runtime_error("加速中断或模型状态无效");
        const double weight = x->quality.ca_weight;
        const double angular = x->quality.angular_ca_weight;
        if (!(angular >= 0 && angular <= 1) || (follow && angular != weight) ||
            (rotation == "cv" && angular != 0) || (rotation == "ca" && angular != 1))
            throw std::runtime_error("自转模型权重错误");
        if (k == 0)
        {
            initial_weight = weight;
            initial_angular = angular;
            if (rotation == "imm" && std::abs(angular - 0.75) > 1e-12)
                throw std::runtime_error("自转 IMM 未使用独立转移率");
        }
        max_change = std::max(max_change, std::abs(angular - initial_angular));
        if (reference && k < 120)
        {
            const auto old = reference->track({a}, time);
            if (!old || old->center != x->center || old->velocity != x->velocity ||
                old->acceleration != x->acceleration || old->theta != x->theta ||
                old->omega != x->omega || old->alpha != x->alpha ||
                old->quality.ca_weight != weight || old->quality.noise_scale != x->quality.noise_scale)
                throw std::runtime_error("省略自转模型与显式 follow 的状态不一致");
        }
        if ((rotation == "cv" && x->alpha != 0) ||
            ((model == "cv" || model == "adaptive") && !x->acceleration.isZero(0)))
            throw std::runtime_error("CV 分量产生了加速度");
        if (model != "imm" && weight != (model == "ca" ? 1.0 : 0.0))
            throw std::runtime_error("单模型 CA 权重错误");
        min_weight = std::min(min_weight, weight);
        max_weight = std::max(max_weight, weight);
        if (k == frames - 1)
        {
            if ((rotation == "ca" && x->alpha < 0.25) ||
                (model == "ca" && x->acceleration.x() < 0.1))
                throw std::runtime_error("固定 CA 分量未估计出正加速度");
            const auto fresh = tracker.track({a}, time + reset_gap(config));
            if (!fresh || fresh->state != TrackState::Detecting || fresh->alpha != 0 ||
                !fresh->acceleration.isZero(0) || fresh->quality.ca_weight != initial_weight ||
                fresh->quality.angular_ca_weight != initial_angular ||
                fresh->quality.noise_scale != 1)
                throw std::runtime_error("重建后残留加速度、模型权重或噪声倍率");
        }
        if (k >= 300)
            sq += (x->armor(0.15, i) - truth(t + 0.15)).squaredNorm();
        if (model == "ca" && k == 599 &&
            (std::abs(x->alpha - 2) > 0.1 || std::abs(x->acceleration.x() - 0.8) > 0.05))
            throw std::runtime_error("加速度未收敛");
    }
    if (rotation == "imm" && max_change < 1e-6)
        throw std::runtime_error("自转 IMM 概率未响应观测");
    if (model == "imm" && !(0 < min_weight && min_weight < max_weight && max_weight < 1))
        throw std::runtime_error("混合概率异常");
    if (!follow)
        return;
    const double error = std::sqrt(sq / 300);
    std::printf("%s accelerating 150ms %.2f mm, CA probability %.4f..%.4f\n",
                model.c_str(), error * 1000, min_weight, max_weight);
    if (error > 0.05 || (model == "ca" && error > 0.005))
        throw std::runtime_error("加速度外推异常");
}

// 受控创新、空帧和超时重建。拒绝的离群值不应推高下一次预测的噪声。
void check_adaptive(const YAML::Node &config, const std::string &model)
{
    using namespace std::chrono_literals;
    constexpr auto interval = 6ms;
    Tracker tracker(config);
    std::chrono::steady_clock::time_point t{};
    Armor a;
    a.solved = true;
    a.xyz = {0, 0, 3};
    a.yaw = pi;
    for (int k = 0; k < 150; ++k)
        tracker.track({a}, t += interval);
    a.yaw += 16 * deg2rad;
    const auto hit = tracker.track({a}, t += interval);
    if (!hit || !hit->quality.observed || hit->quality.nis <= 4 ||
        (hit->quality.noise_scale > 1) != (model == "adaptive"))
        throw std::runtime_error("创新与噪声倍率不符");
    a.xyz.y() = 2;
    const auto miss = tracker.track({a}, t += interval);
    if (!miss || miss->quality.observed || miss->quality.noise_scale > hit->quality.noise_scale)
        throw std::runtime_error("异常值放大了过程噪声");
    // 本帧没有校正，CV 角速度方差的增量应为 q·dt，仅 follow 继承上一帧倍率。
    const auto rotation = config["track_rotation_model"].as<std::string>();
    if (model == "adaptive" && (rotation == "cv" || rotation == "follow"))
    {
        const double scale = rotation == "follow" ? hit->quality.noise_scale : 1.0;
        const double q = config["track_rotation_noise"].as<double>();
        const double dt = std::chrono::duration<double>(interval).count();
        const double before = hit->quality.omega_sigma;
        const double after = miss->quality.omega_sigma;
        const double expected = before * before + q * scale * dt;
        if (!std::isfinite(after) || std::abs(after * after - expected) > 1e-10 * expected)
            throw std::runtime_error("自转 CV 的角速度方差增量与倍率设置不符");
    }
    const auto fresh = tracker.track({a}, t += reset_gap(config));
    if (!fresh || fresh->quality.noise_scale != 1)
        throw std::runtime_error("新轨迹继承了自适应过程噪声");
}

void replay_all(const YAML::Node &config)
{
    check_crossing(config);
    replay(config, {"static", 0, 0, 0, 0, 0, false});
    replay(config, {"linear", 0.5, 0, 0, 0, 0, false});
    replay(config, {"accel", -0.9, 0.3, 0, 0, 0, false});
    replay(config, {"stop", 1, 0, 0, 0, 0, true});
    replay(config, {"spin", 0, 0, 5, 0, 0, false});
    replay(config, {"unequal", 0, 0, 5, 0.08, 0.08, false});
    replay(config, {"combined", 0.4, 0, -5, 0.08, -0.08, false});
}

// 固定 CA 自转时，把两支的平移噪声降到可忽略，首次校正应和单模型得到相同角加速度。
void check_rotation_prior(const YAML::Node &source)
{
    auto config = YAML::Clone(source);
    config["track_rotation_model"] = "ca";
    config["track_process_noise"] = 1e-10;
    config["track_jerk_noise"] = 1e-10;
    config["track_rotation_noise"] = 1.0;
    config["track_cv_to_ca"] = 1.0;
    config["track_ca_to_cv"] = 1.0;
    const auto first_alpha = [&](const char *model)
    {
        config["track_motion_model"] = model;
        Tracker tracker(config);
        Armor a;
        a.solved = true;
        a.xyz = {0, 0, 3};
        a.yaw = pi;
        const std::chrono::steady_clock::time_point start{};
        tracker.track({a}, start);
        a.yaw += 0.01;
        const auto target = tracker.track({a}, start + std::chrono::milliseconds(10));
        if (!target || !target->quality.observed || !(target->alpha > 0))
            throw std::runtime_error("首次校正未得到有效角加速度");
        return target->alpha;
    };
    const double reference = first_alpha("cv");
    if (std::abs(first_alpha("imm") - reference) > reference * 1e-6)
        throw std::runtime_error("固定 CA 自转的两支未共享角加速度先验");
}

// 匀速平移叠加 1 Hz 变速自转，3 s 后恢复匀角速。两种模式共用观测和转移率。
void check_periodic(const YAML::Node &source, const std::string &rotation)
{
    auto config = YAML::Clone(source);
    config["track_motion_model"] = "imm";
    config["track_rotation_model"] = rotation;
    config.remove("track_rotation_cv_to_ca");
    config.remove("track_rotation_ca_to_cv");
    Tracker tracker(config);
    const std::chrono::steady_clock::time_point start{};
    double center_sq = 0, omega_sq = 0, gap = 0;
    double peak = 0, recovery_peak = 0;
    int count = 0;
    for (int k = 0; k < 800; ++k)
    {
        const double t = 0.006 * k;
        const double phase = 2 * pi * std::min(t, 3.0);
        const double theta = 5 * t + (1 - std::cos(phase)) / pi;
        const double yaw = pi + std::remainder(theta, plate_spacing());
        const Eigen::Vector3d center(0.4 * t, 0, 3.2);
        Armor a;
        a.solved = true;
        a.yaw = std::remainder(yaw, 2 * pi);
        a.xyz = center + radius_m * Eigen::Vector3d(std::sin(yaw), 0, std::cos(yaw));
        const auto x = tracker.track({a}, start + std::chrono::milliseconds(6 * k));
        if (!x || !x->quality.observed || !x->center.allFinite() || !std::isfinite(x->omega))
            throw std::runtime_error("周期变速轨迹中断或状态无效");
        if (k < 100)
            continue;
        center_sq += (x->center - center).squaredNorm();
        const double error = x->omega - (5 + 2 * std::sin(phase));
        omega_sq += error * error;
        peak = std::max(peak, std::abs(error));
        if (t >= 3.6)
            recovery_peak = std::max(recovery_peak, std::abs(error));
        gap = std::max(gap, std::abs(x->quality.angular_ca_weight - x->quality.ca_weight));
        ++count;
    }
    const double center_rmse = std::sqrt(center_sq / count);
    const double omega_rmse = std::sqrt(omega_sq / count);
    std::printf("periodic %s: center RMSE %.3f mm, omega RMSE %.3f rad/s, max gap %.5f\n",
                rotation.c_str(), 1000 * center_rmse, omega_rmse, gap);
    std::printf("omega peak %.5f, recovery peak %.5f rad/s\n", peak, recovery_peak);
    // 仅用于该确定性轨迹。周期结束 0.6 s 后单独限制角速度误差峰值。
    const bool follow = rotation == "follow";
    if (center_rmse > 0.010 || omega_rmse > (follow ? 1.05 : 0.95) || peak > 1.8 ||
        recovery_peak > (follow ? 0.07 : 0.02))
        throw std::runtime_error("周期变速或恢复匀角速时的估计误差超限");
    if (follow ? gap != 0 : gap < 1e-5)
        throw std::runtime_error("周期变速下平移和自转权重未按配置分离");
}

void check_models(const YAML::Node &source)
{
    check_rotation_prior(source);
    check_periodic(source, "follow");
    check_periodic(source, "imm");
    for (const std::string model : {"cv", "adaptive", "ca", "imm"})
    {
        // Node 拷贝会共享数据。先移除旧键再赋值，避免改动引用同一锚点的其他参数。
        auto legacy = YAML::Clone(source);
        legacy.remove("track_motion_model");
        legacy.remove("track_rotation_model");
        legacy.remove("track_rotation_cv_to_ca");
        legacy.remove("track_rotation_ca_to_cv");
        legacy["track_motion_model"] = model;
        for (const std::string rotation : {"follow", "cv", "ca", "imm"})
        {
            auto config = YAML::Clone(legacy);
            config["track_rotation_model"] = rotation;
            if (rotation == "imm")
            {
                config["track_rotation_cv_to_ca"] = 3.0;
                config["track_rotation_ca_to_cv"] = 1.0;
            }
            const bool follow = rotation == "follow";
            std::printf("model=%s rotation=%s\n", model.c_str(), rotation.c_str());
            if (follow || model == "adaptive")
                check_adaptive(config, model);
            check_acceleration(config, model, rotation, follow ? &legacy : nullptr);
            if (follow)
                replay_all(config);
        }
    }

    auto invalid = YAML::Clone(source);
    invalid.remove("track_rotation_model");
    invalid["track_rotation_model"] = "invalid";
    try
    {
        Tracker tracker(invalid);
    }
    catch (const std::invalid_argument &)
    {
        return;
    }
    throw std::runtime_error("未拒绝未知自转模型");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--models"))
    {
        std::fprintf(stderr, "用法：tracker_motion_test <config.yaml> [--models]\n");
        return 1;
    }
    const auto config = YAML::LoadFile(argv[1]);
    if (argc == 3)
        check_models(config);
    else
        replay_all(config);
}
