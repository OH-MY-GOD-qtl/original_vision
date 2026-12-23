// 离线小车运动评测，输出 CSV。--check 校验数学结果并单次运行所有场景，结束后自动退出。
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <random>

#include "pose_filter.hpp"
#include "trials.hpp"
#include "tools/statistics.hpp"

namespace benchmark
{
struct Scene
{
    const char *name;
    Pose (*truth)(double);
};

// x 向右、z 向前。圆弧只改变平移方向，原地转动只改变朝向。
const Scene scenes[] = {
    {"straight", [](double t) { return Pose(t, 0, 0, 0); }},
    {"accelerate", [](double t) { return Pose(0.3 * t * t, 0, 0, 0); }},
    {"stop", [](double t) { return Pose(std::min(t, 3.0), 0, 0, 0); }},
    {"arc", [](double t) { return Pose(std::sin(t), 0, 1 - std::cos(t), 0); }},
    {"oscillate", [](double t) { return Pose(0.5 * std::sin(4 * t), 0, 0, 0); }},
    {"slow", [](double t) { return Pose(0.5 * std::sin(2 * t), 0, 0, 0); }},
    {"fast", [](double t) { return Pose(0.5 * std::sin(6 * t), 0, 0, 0); }},
    {"yaw_wave", [](double t) { return Pose(t, 0, 0, std::sin(4 * t)); }},
    {"mixed", [](double t) { return Pose(0.5 * std::sin(4 * t), 0, 0, std::sin(4 * t)); }},
    {"spin", [](double t) { return Pose(0, 0, 0, 3 * t); }},
};

struct Metrics
{
    double distance = 0, squared = 0, yaw_squared = 0, nis = 0, nees = 0;
    double weight = 0, entropy = 0, scale = 0, settle_ms = 0;
    double yaw_weight = 0, yaw_scale = 0;
    int settled = 0, pairs = 0;
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    Eigen::Matrix2d products = Eigen::Matrix2d::Zero();
    std::vector<double> times;

    void trial(Mode mode, const Scene &scene, const std::vector<Pose> &noise)
    {
        Filter filter(mode);
        int streak = 0;
        bool converged = false;
        double previous = 0;
        for (size_t i = 0; i < noise.size(); ++i)
        {
            const Pose truth = scene.truth((i + 1) * dt);
            Pose z = truth + noise[i];
            z[3] = std::remainder(z[3], 2 * pi);
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            filter.step(z);
            const auto elapsed = Clock::now() - start;
            times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());

            const auto &e = filter.state;
            const Eigen::Vector3d error = e.x.head<3>() - truth.head<3>();
            const Eigen::LLT<Eigen::Matrix3d> position(e.P.topLeftCorner<3, 3>());
            if (position.info() != Eigen::Success)
                throw std::runtime_error("后验位置协方差非正定");
            nees += position.matrixL().solve(error).squaredNorm();
            distance += error.norm();
            squared += error.squaredNorm();
            const double yaw = std::remainder(e.x[motion::Theta] - truth[3], 2 * pi);
            yaw_squared += yaw * yaw;
            streak = error.norm() <= 0.03 ? streak + 1 : 0;
            if (!converged && streak == 10)
            {
                ++settled;
                settle_ms += (i + 1) * dt * 1000;
                converged = true;
            }

            const Pose white = Innovation(filter.prior, z).white;
            nis += white.squaredNorm();
            if (i > 0)
            {
                const Eigen::Vector2d pair(previous, white[0]);
                sum += pair;
                products += pair * pair.transpose();
                ++pairs;
            }
            previous = white[0];
            scale += filter.noise.scale;
            yaw_scale += filter.yaw_noise.scale;
            yaw_weight += filter.yaw_imm.ca_weight;
            const double p = filter.imm.ca_weight;
            weight += p;
            if (p > 0 && p < 1)
                entropy -= p * std::log2(p) + (1 - p) * std::log2(1 - p);
        }
    }

    void report(const char *scene, const char *mode, Mode id) const
    {
        const double n = times.size();
        const Eigen::Matrix2d cov = products - sum * sum.transpose() / pairs;
        const double lag = cov(0, 1) / std::sqrt(cov(0, 0) * cov(1, 1));
        if (!std::isfinite(distance + squared + yaw_squared + nis + nees + lag + scale + weight +
                           yaw_weight + yaw_scale) ||
            std::abs(lag) > 1.000001 || weight < 0 || weight > n || scale < n || scale > 10 * n ||
            yaw_weight < 0 || yaw_weight > n || yaw_scale < n || yaw_scale > 10 * n)
            throw std::runtime_error("评测统计量无效");
        std::cout << scene << ',' << mode << ',' << n << ',' << 1000 * std::sqrt(squared / n)
                  << ',' << 1000 * distance / n << ',' << vision::rad2deg * std::sqrt(yaw_squared / n)
                  << ',' << nis / n << ',' << nees / n << ',' << lag << ',' << settled << ',';
        if (settled)
            std::cout << settle_ms / settled;
        std::cout << ',';
        if (id == Mode::Imm || id == Mode::SplitImm)
            std::cout << weight / n << ',' << entropy / n;
        else
            std::cout << ',';
        std::cout << ',';
        if (id == Mode::Adaptive || id == Mode::SplitAdaptive)
            std::cout << scale / n;
        std::cout << ',';
        if (id == Mode::SplitImm)
            std::cout << yaw_weight / n;
        std::cout << ',';
        if (id == Mode::SplitAdaptive)
            std::cout << yaw_scale / n;
        for (int p : {50, 95, 99})
            std::cout << ',' << vision::percentile(times, p);
        std::cout << '\n';
    }
};

void check_update()
{
    Estimate e;
    e.P *= sigma[0] * sigma[0];
    e.cross(0, 0) = 0.01;
    e.variance.setIdentity();
    const Innovation innovation(e, Pose(0.04, 0, 0, 2 * pi));
    innovation.correct(e);
    if (std::abs(innovation.white.squaredNorm() - 2) > 1e-10 ||
        std::abs(e.x[0] - 0.02) > 1e-10 || std::abs(e.P(0, 0) - 0.0002) > 1e-10 ||
        std::abs(e.acceleration[0] - 0.5) > 1e-10 || std::abs(e.cross(0, 0) - 0.005) > 1e-10 ||
        std::abs(e.variance(0, 0) - 0.875) > 1e-10)
        throw std::runtime_error("位姿校正与解析解不符");
}

void check_singer()
{
    Estimate full;
    full.acceleration << 1, 2, -1, 3;
    full.cross(0, 0) = 0.25;
    full.variance.setIdentity();
    Estimate split = full, ca = full;
    motion::predict(full, singer, rotation);
    const auto half = motion::singer_step(dt / 2, tau, maneuver_jerk);
    const auto half_rotation = motion::ca_step(dt / 2, angular_jerk);
    motion::predict(split, half, half_rotation);
    motion::predict(split, half, half_rotation);
    predict_ca(ca, dt, 0, angular_jerk);
    const double decay = std::exp(-dt / tau);
    const double variance = maneuver_jerk * tau / 2 * (1 - decay * decay);
    if (!full.x.isApprox(split.x) || !full.acceleration.isApprox(split.acceleration) ||
        !full.P.isApprox(split.P) || !full.cross.isApprox(split.cross) ||
        !full.variance.isApprox(split.variance) ||
        std::abs(full.acceleration[0] - decay) > 1e-12 ||
        std::abs(full.variance(0, 0) - decay * decay - variance) > 1e-12 ||
        !full.x.segment<2>(motion::Theta).isApprox(ca.x.segment<2>(motion::Theta)))
        throw std::runtime_error("Singer 分步传播、衰减或角运动不一致");
}

// 只改变一组观测，另一组的后验与策略应保持相同。
void check_independence()
{
    for (auto mode : {Mode::SplitImm, Mode::SplitAdaptive})
    {
        Filter base(mode), turn(mode), move(mode);
        for (int k = 0; k < 20; ++k)
        {
            base.step(Pose::Zero());
            turn.step(Pose(0, 0, 0, 0.1 * (k % 2)));
            move.step(Pose(0.2 * (k % 2), 0, 0, 0));
            if (base.state.x.head<6>() != turn.state.x.head<6>() ||
                base.state.x.segment<2>(motion::Theta) != move.state.x.segment<2>(motion::Theta) ||
                base.noise.scale != turn.noise.scale || base.yaw_noise.scale != move.yaw_noise.scale ||
                base.imm.ca_weight != turn.imm.ca_weight ||
                base.yaw_imm.ca_weight != move.yaw_imm.ca_weight)
                throw std::runtime_error("独立策略受到另一组观测影响");
        }
        if (mode == Mode::SplitAdaptive && (turn.yaw_noise.scale <= 1 || move.noise.scale <= 1))
            throw std::runtime_error("独立倍率未响应各自的观测");
        if (mode == Mode::SplitImm && (turn.yaw_imm.ca_weight == base.yaw_imm.ca_weight ||
                                       move.imm.ca_weight == base.imm.ca_weight))
            throw std::runtime_error("独立概率未响应各自的观测");
    }
}

void run(Trials trials)
{
    constexpr Mode modes[] = {Mode::Cv, Mode::Ca, Mode::Adaptive, Mode::Imm,
                              Mode::ManeuverCa, Mode::Singer, Mode::SplitImm, Mode::SplitAdaptive};
    constexpr const char *names[] = {"cv", "ca", "adaptive", "imm", "ca_q40", "singer",
                                     "split_imm", "split_adaptive"};
    for (const auto &scene : scenes)
    {
        std::array<Metrics, std::size(modes)> results;
        for (int seed = trials.first; seed < trials.end; ++seed)
        {
            std::mt19937 rng(seed);
            std::normal_distribution<double> normal;
            std::vector<Pose> noise(300);
            for (auto &sample : noise)
                for (int j = 0; j < 4; ++j)
                    sample[j] = sigma[j] * normal(rng);
            for (size_t i = 0; i < results.size(); ++i)
                results[i].trial(modes[i], scene, noise);
        }
        for (size_t i = 0; i < results.size(); ++i)
        {
            trials.prefix();
            results[i].report(scene.name, names[i], modes[i]);
        }
    }
}
} // namespace benchmark

int main(int argc, char **argv)
{
    benchmark::check_update();
    benchmark::check_singer();
    benchmark::check_independence();
    constexpr auto header = "scene,mode,frames,rmse_mm,mae_mm,yaw_rmse_deg,nis4,nees3,lag1_x,"
                            "settled,settle_ms,ca_weight,entropy_bits,adaptive_scale,yaw_ca_weight,"
                            "yaw_scale,p50_us,p95_us,p99_us";
    return benchmark::run_trials(argc, argv, header, benchmark::run);
}
