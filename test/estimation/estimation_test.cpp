// 离线估计回归：Adaptive 倍率、联合 IMM 交互、相位跨界、交叉协方差和失败回滚。
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "angle.hpp"
#include "estimation/adaptive.hpp"
#include "estimation/motion_filter.hpp"

namespace
{
using namespace vision;

static_assert(!std::is_default_constructible_v<estimation::Imm>);
static_assert(!std::is_default_constructible_v<estimation::AdaptiveNoise>);

template <typename Strategy> void expect_invalid(double first, double second)
{
    try
    {
        (void)Strategy(first, second);
    }
    catch (const std::invalid_argument &)
    {
        return;
    }
    throw std::runtime_error("估计策略接受了无效参数");
}

void check_adaptive()
{
    estimation::AdaptiveNoise noise{1.0, 3.0};
    auto xyz = noise, yaw = noise;
    xyz.update(0.2, 6, 1, 3);
    yaw.update(0.2, 2, 1, 1);
    if (xyz.scale != yaw.scale || xyz.scale <= 1)
        throw std::runtime_error("相同归一化新息产生不同倍率");
    const double half_life = std::log(2.0);
    noise.update(half_life, 16, 2);
    if (std::abs(noise.scale - 1.5) > 1e-12)
        throw std::runtime_error("未使用每帧平均 NIS");
    noise.update(half_life, 100, 1);
    if (std::abs(noise.scale - 2.25) > 1e-12)
        throw std::runtime_error("目标倍率未限幅");
    noise.update(half_life, 0, 0);
    if (std::abs(noise.scale - 1.625) > 1e-12)
        throw std::runtime_error("空帧未向基准回落");
}

// 固定自转 CA 时只放大平移 CV 噪声。用无观测的一步隔离测量校正。
void check_adaptive_fixed_ca()
{
    using estimation::Strategy;
    using motion::Model;
    estimation::MotionFilter filter({Strategy::Adaptive, Model::CV, {2, 1}, {1, 3}},
                                    {Strategy::Fixed, Model::CA, {3, 6}, {1, 3}}, {0.1, 3});
    filter.reset({});
    const auto &initial = filter.estimate();
    if (!initial.cross.isZero(0) || initial.variance(3, 3) != 3)
        throw std::runtime_error("零交叉协方差时应保留 CA 先验方差");
    constexpr double dt = 0.1;
    filter.finish_frame(dt, 12, 1);
    const double scale = filter.noise_scale();
    filter.predict(dt);
    const auto &e = filter.estimate();
    const double omega_var = 1 + 3 * dt * dt + 6 * dt * dt * dt / 3;
    if (!(scale > 1) || std::abs(e.P(3, 3) - (1 + 2 * scale * dt)) > 1e-12 ||
        std::abs(e.P(motion::Omega, motion::Omega) - omega_var) > 1e-12 ||
        std::abs(e.variance(3, 3) - (3 + 6 * dt)) > 1e-12 ||
        std::abs(e.cross(motion::Omega, 3) - (3 * dt + 3 * dt * dt)) > 1e-12)
        throw std::runtime_error("Adaptive 倍率作用范围或固定 CA 自转传播错误");
}

void check_reset()
{
    motion::Estimate cv, ca;
    // 两支都使用匀角加速度，平移先验不同。保留非零交叉项以检测隐式清零。
    cv.variance(3, 3) = 2;
    cv.cross(motion::Omega, 3) = 0.25;
    cv.acceleration(3) = 0.5;
    ca = cv;
    ca.variance.diagonal().head<3>().setConstant(4);
    ca.x(0) = 1;
    ca.P(0, 0) = 3;

    estimation::Imm imm{1, 3};
    imm.reset(cv, ca);
    const auto fused = imm.fused();
    if (imm.cv.x != cv.x || imm.ca.x != ca.x || imm.cv.P != cv.P || imm.ca.P != ca.P ||
        imm.cv.acceleration != cv.acceleration || imm.ca.acceleration != ca.acceleration ||
        imm.cv.cross != cv.cross || imm.ca.cross != ca.cross ||
        imm.cv.variance != cv.variance || imm.ca.variance != ca.variance ||
        fused.variance(3, 3) != 2 || fused.variance(0, 0) != 1)
        throw std::runtime_error("IMM 重置改变了调用方提供的分支先验");
}

void check_joint_imm()
{
    using motion::Estimate;
    using motion::Model;
    estimation::JointImm bank{{Model::CV, true, {1, 3}}, {Model::CV, true, {3, 1}}, false};
    bank.reset({}, 1, 1);
    // 用加速度先验识别各支，无需知道分支的存储顺序。
    const double boost = std::log(3.0);
    const auto favor_linear = [&](Estimate &e, double &score)
    {
        score = e.variance(0, 0) > 0 ? boost : 0;
        return true;
    };
    const auto favor_angular_cv = [&](Estimate &e, double &score)
    {
        score = e.variance(3, 3) == 0 ? boost : 0;
        return true;
    };
    if (!bank.update(favor_linear) || std::abs(bank.linear_weight() - 0.5) > 1e-12 ||
        std::abs(bank.angular_weight() - 0.75) > 1e-12)
        throw std::runtime_error("平移证据改变了独立自转先验");
    if (!bank.update(favor_angular_cv) || std::abs(bank.linear_weight() - 0.5) > 1e-12 ||
        std::abs(bank.angular_weight() - 0.5) > 1e-12)
        throw std::runtime_error("自转证据改变了独立平移先验");

    // 仅对角分支有质量，二者完全相关。半衰期后模式协方差保留四分之一。
    const auto diagonal = [](Estimate &e, double &score)
    {
        const bool linear = e.variance(0, 0) > 0;
        const bool angular = e.variance(3, 3) > 0;
        score = linear == angular ? 0 : -1000;
        e.x(0) = linear;
        e.acceleration(3) = angular;
        return true;
    };
    if (!bank.update(diagonal) || std::abs(bank.estimate().cross(0, 3) - 0.25) > 1e-12)
        throw std::runtime_error("联合后验丢失交叉协方差");
    bank.predict(std::log(2.0) / 4, {1, 1}, {1, 1}, 1, 1);
    if (std::abs(bank.linear_weight() - 0.375) > 1e-12 ||
        std::abs(bank.angular_weight() - 0.625) > 1e-12 ||
        std::abs(bank.estimate().x(0) - 0.5) > 1e-12)
        throw std::runtime_error("联合先验转移错误");
    // 用 CA/CA 指示变量的后验均值读出联合概率。
    const auto joint = [](Estimate &e, double &score)
    {
        score = 0;
        e.x(0) = e.variance(0, 0) > 0 && e.variance(3, 3) > 0;
        return true;
    };
    if (!bank.update(joint) || std::abs(bank.estimate().x(0) - (0.375 * 0.625 + 0.0625)) > 1e-12)
        throw std::runtime_error("联合转移丢失模式相关性");
}

void check_rollback()
{
    using estimation::Strategy;
    using motion::Model;
    for (auto strategy : {Strategy::Fixed, Strategy::IMM})
    {
        estimation::AxisConfig axis{strategy, Model::CV, {1, 1}, {1, 3}};
        estimation::MotionFilter filter(axis, axis, {0.06, 3});
        filter.reset({});
        const double prior = filter.linear_weight();
        int remaining = strategy == Strategy::IMM ? 2 : 1;
        const auto fail = [&](motion::Estimate &e, double &score)
        {
            e.x(0) = 100;
            score = 10;
            return --remaining > 0;
        };
        if (filter.update(fail) || filter.estimate().x(0) != 0 || filter.linear_weight() != prior)
            throw std::runtime_error("失败校正污染融合结果");
        filter.predict(0.01);
        if (filter.estimate().x(0) != 0 || std::abs(filter.linear_weight() - prior) > 1e-12)
            throw std::runtime_error("失败校正污染下一次预测");
    }
}

// 离线双分支与生产 follow 用同一组证据，包含概率下溢和后续转移恢复。
void check_follow_equivalence()
{
    using motion::Model;
    estimation::Imm offline{1, 3};
    motion::Estimate ca;
    ca.variance.setIdentity();
    offline.reset({}, ca);
    estimation::JointImm follow{{Model::CV, true, {1, 3}}, {Model::CV, false, {3, 1}}, true};
    follow.reset({}, 1, 1);
    for (double evidence : {2.0, -1000.0, 1.0, 1000.0, -1.0})
    {
        offline.interact(0.02);
        motion::predict_cv(offline.cv, 0.02, 1, 1);
        motion::predict_ca(offline.ca, 0.02, 1, 1);
        follow.predict(0.02, {1, 1}, {1, 1}, 1, 1);
        const auto correct = [evidence](motion::Estimate &e, double &score)
        {
            score = e.variance(0, 0) > 0 ? evidence : 0;
            return true;
        };
        if (!offline.reweight(0, evidence) || !follow.update(correct) ||
            std::abs(offline.ca_weight - follow.linear_weight()) > 1e-12 ||
            follow.linear_weight() != follow.angular_weight() ||
            !offline.fused().P.isApprox(follow.estimate().P, 1e-12))
            throw std::runtime_error("双分支与 follow 在相同证据下不一致");
    }
    const auto prior = offline.ca_weight;
    if (offline.reweight(0, std::numeric_limits<double>::quiet_NaN()) || offline.ca_weight != prior)
        throw std::runtime_error("非法似然改变了模型概率");
}

void check_imm()
{
    motion::Estimate cv, ca;
    ca.variance.setIdentity();
    estimation::Imm imm{1, 3};
    imm.reset(cv, ca);
    if (imm.ca_weight != 0.25 || !imm.cv.variance.isZero() ||
        !imm.fused().variance.isApprox(0.25 * Eigen::Matrix4d::Identity()))
        throw std::runtime_error("IMM 初始概率或加速度方差错误");

    // 两个对数似然都很小，CA 的似然恰好是 CV 的三倍。
    if (!imm.reweight(-1000, -1000 + std::log(3.0)) || std::abs(imm.ca_weight - 0.5) > 1e-12)
        throw std::runtime_error("后验概率归一化错误");
    imm.cv.x(motion::Theta) = 179 * deg2rad;
    imm.ca.x(motion::Theta) = -179 * deg2rad;
    imm.ca.x(0) = 2;
    imm.ca.acceleration(0) = 4;
    const auto fused = imm.fused();
    if (std::abs(fused.x(motion::Theta) - pi) > 1e-12 ||
        std::abs(fused.P(motion::Theta, motion::Theta) - 1 - deg2rad * deg2rad) > 1e-12 ||
        std::abs(fused.P(0, 0) - 2) > 1e-12 || std::abs(fused.cross(0, 0) - 2) > 1e-12 ||
        std::abs(fused.variance(0, 0) - 4.5) > 1e-12)
        throw std::runtime_error("相位跨界或分支分歧项错误");

    imm.interact(std::log(2.0) / 4);
    if (std::abs(imm.ca_weight - 0.375) > 1e-12 || std::abs(imm.cv.x(0) - 0.6) > 1e-12 ||
        std::abs(imm.ca.x(0) - 5.0 / 3) > 1e-12)
        throw std::runtime_error("交互初值或先验概率错误");
    imm.reset(cv, ca);
    if (imm.ca_weight != 0.25 || !imm.fused().x.isZero())
        throw std::runtime_error("新轨迹继承了旧分支");
}
} // namespace

int main()
{
    expect_invalid<estimation::AdaptiveNoise>(0, 3);
    expect_invalid<estimation::AdaptiveNoise>(1, 0.5);
    expect_invalid<estimation::Imm>(-1, 3);
    expect_invalid<estimation::Imm>(1, std::numeric_limits<double>::infinity());
    check_adaptive();
    check_adaptive_fixed_ca();
    check_reset();
    check_imm();
    check_joint_imm();
    check_follow_equivalence();
    check_rollback();
}
