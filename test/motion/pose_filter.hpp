// 离线小车实验，直接观测 [x, y, z, yaw]，单位 m、rad。复用项目的运动预测与估计策略。
#pragma once

#include <cmath>
#include <stdexcept>

#include <Eigen/Cholesky>

#include "angle.hpp"
#include "estimation/adaptive.hpp"
#include "estimation/imm.hpp"
#include "motion/prediction.hpp"

namespace benchmark
{
namespace motion = vision::motion;
namespace estimation = vision::estimation;
using vision::pi;
using motion::Estimate;
using Pose = Eigen::Vector4d;

constexpr double dt = 0.02;
constexpr double tau = 0.2;            // Singer 平移加速度相关时间，s
constexpr double maneuver_jerk = 40.0; // 高机动 CA 和 Singer 共用的平移谱密度，m²/s⁵
constexpr double angular_jerk = 2.0;   // CA 和 Singer 共用的角运动谱密度，rad²/s⁵
inline const auto singer = motion::singer_step(dt, tau, maneuver_jerk);
inline const auto rotation = motion::ca_step(dt, angular_jerk);
inline const Pose sigma(0.02, 0.02, 0.02, 0.01);
inline const motion::Cross Ht = []
{
    motion::Cross h = motion::Cross::Zero();
    h.topLeftCorner<3, 3>().setIdentity();
    h(motion::Theta, 3) = 1;
    return h;
}();

struct Innovation
{
    motion::Cross ph;
    Eigen::LLT<Eigen::Matrix4d> factor;
    Pose residual, white;

    Innovation(const Estimate &e, const Pose &z) : ph(e.P * Ht), residual(z - Ht.transpose() * e.x)
    {
        residual[3] = std::remainder(residual[3], 2 * pi);
        Eigen::Matrix4d s = Ht.transpose() * ph;
        s.diagonal() += sigma.cwiseProduct(sigma);
        factor.compute(s);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("新息协方差非正定");
        white = factor.matrixL().solve(residual);
    }

    // 增广状态按块校正。两支观测维数相同，对数似然可省略公共常数。
    double correct(Estimate &e) const
    {
        const Eigen::Matrix4d ah = e.cross.transpose() * Ht;
        const motion::Cross k = factor.solve(ph.transpose()).transpose();
        const Eigen::Matrix4d ka = factor.solve(ah.transpose()).transpose();
        e.x += k * residual;
        e.acceleration += ka * residual;
        e.P -= k * ph.transpose();
        e.cross -= k * ah.transpose();
        e.variance -= ka * ah.transpose();
        return -0.5 * white.squaredNorm() - factor.matrixLLT().diagonal().array().log().sum();
    }
};

enum class Mode
{
    Cv,
    Ca,
    Adaptive,
    Imm,
    ManeuverCa,
    Singer,
    SplitImm,
    SplitAdaptive
};

struct Filter
{
    Mode mode;
    Estimate state, prior;
    estimation::AdaptiveNoise noise{0.2, 10};
    estimation::Imm imm{0.5, 1.0};
    estimation::Imm yaw_imm{0.5, 1.0};
    estimation::AdaptiveNoise yaw_noise{0.2, 10};

    explicit Filter(Mode m) : mode(m)
    {
        // 真值从原点出发，给所有模式相同的初始位置误差与速度先验。
        state.x[0] = 0.1;
        state.P.diagonal().head<3>().setConstant(0.01);
        state.P(motion::Theta, motion::Theta) = 0.01;
        if (mode == Mode::SplitImm)
        {
            // 仅适用于直接且独立的位姿观测。每组保留各自的状态块，另一组方差置零。
            Estimate yaw;
            yaw.P.setZero();
            yaw.P.block<2, 2>(motion::Theta, motion::Theta) =
                state.P.block<2, 2>(motion::Theta, motion::Theta);
            auto yaw_ca = yaw;
            yaw_ca.variance(3, 3) = 1;
            yaw_imm.reset(yaw, yaw_ca);
            state.P.block<2, 2>(motion::Theta, motion::Theta).setZero();
        }
        if (mode == Mode::Imm || mode == Mode::SplitImm)
        {
            auto ca = state;
            ca.variance.diagonal().head<3>().setOnes();
            if (mode == Mode::Imm)
                ca.variance(3, 3) = 1;
            imm.reset(state, ca);
        }
        else if (mode == Mode::Ca || mode == Mode::ManeuverCa || mode == Mode::Singer)
            state.variance.setIdentity();
    }

    // 独立运行和 IMM 分支使用相同的基础谱密度，只有 Adaptive 缩放 CV 噪声。
    void predict_velocity(Estimate &cv) const
    {
        predict_cv(cv, dt, 0.1 * noise.scale, 0.2 * noise.scale);
    }

    static void predict_acceleration(Estimate &ca)
    {
        predict_ca(ca, dt, 1.0, angular_jerk);
    }

    static void correct_imm(estimation::Imm &bank, const Pose &z)
    {
        const double cv = Innovation(bank.cv, z).correct(bank.cv);
        const double ca = Innovation(bank.ca, z).correct(bank.ca);
        if (!bank.reweight(cv, ca))
            throw std::runtime_error("IMM 权重无效");
    }

    Estimate combined() const
    {
        auto result = imm.fused();
        const auto angle = yaw_imm.fused();
        result.x += angle.x;
        result.P += angle.P;
        result.acceleration += angle.acceleration;
        result.cross += angle.cross;
        result.variance += angle.variance;
        return result;
    }

    void split_imm(const Pose &z)
    {
        imm.interact(dt);
        yaw_imm.interact(dt);
        const auto inactive = motion::cv_step(dt, 0);
        motion::predict(imm.cv, motion::cv_step(dt, 0.1), inactive);
        motion::predict(imm.ca, motion::ca_step(dt, 1.0), inactive);
        motion::predict(yaw_imm.cv, inactive, motion::cv_step(dt, 0.2));
        motion::predict(yaw_imm.ca, inactive, rotation);
        prior = combined();
        // 未使用的维度只贡献两分支相同的似然常数。
        correct_imm(imm, Pose(z[0], z[1], z[2], 0));
        correct_imm(yaw_imm, Pose(0, 0, 0, z[3]));
        state = combined();
    }

    void step(const Pose &z)
    {
        if (mode == Mode::SplitImm)
            return split_imm(z);
        if (mode == Mode::Imm)
        {
            imm.interact(dt);
            predict_velocity(imm.cv);
            predict_acceleration(imm.ca);
            prior = imm.fused();
            correct_imm(imm, z);
            state = imm.fused();
            return;
        }
        if (mode == Mode::SplitAdaptive)
            predict_cv(state, dt, 0.1 * noise.scale, 0.2 * yaw_noise.scale);
        else if (mode == Mode::Singer)
            motion::predict(state, singer, rotation);
        else if (mode == Mode::ManeuverCa)
            predict_ca(state, dt, maneuver_jerk, angular_jerk);
        else if (mode == Mode::Ca)
            predict_acceleration(state);
        else
            predict_velocity(state);
        prior = state;
        const Innovation innovation(prior, z);
        innovation.correct(state);
        if (mode == Mode::Adaptive)
            noise.update(dt, innovation.white.squaredNorm(), 1);
        if (mode == Mode::SplitAdaptive)
        {
            noise.update(dt, innovation.white.head<3>().squaredNorm(), 1, 3);
            yaw_noise.update(dt, innovation.white.tail<1>().squaredNorm(), 1, 1);
        }
    }
};
} // namespace benchmark
