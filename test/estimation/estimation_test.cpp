// 离线估计策略回归：检查自适应倍率、IMM 概率、相位跨界和分支协方差。
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "angle.hpp"
#include "estimation/adaptive.hpp"
#include "estimation/imm.hpp"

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
    check_reset();
    check_imm();
}
