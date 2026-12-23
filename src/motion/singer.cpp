#include "motion/prediction.hpp"

#include <cmath>
#include <stdexcept>

namespace vision::motion
{
namespace
{
Eigen::Vector3d response(double t, double tau)
{
    const double u = t / tau;
    const double v = -tau * std::expm1(-u);
    // 时间常数很大时 t 与 v 几乎相等，展开位置项以保留匀加速极限。
    const double p = u < 1e-4 ? t * t * (0.5 - u / 6 + u * u / 24) : tau * (t - v);
    return {p, v, std::exp(-u)};
}

// 对短采样间隔用四点 Gauss-Legendre 积分，避免直接计算闭式 Q 时小量相减。
Eigen::Matrix3d singer_noise(double t, double tau, double jerk)
{
    Eigen::Matrix3d q = Eigen::Matrix3d::Zero();
    for (double sign : {-1.0, 1.0})
    {
        const double node = std::sqrt((3 + sign * 2 * std::sqrt(1.2)) / 7);
        const double weight = (18 - sign * std::sqrt(30.0)) / 36;
        const auto a = response(t * (1 - node) / 2, tau);
        const auto b = response(t * (1 + node) / 2, tau);
        q += weight * (a * a.transpose() + b * b.transpose());
    }
    return jerk * t / 2 * q;
}
} // namespace

AxisStep singer_step(double dt, double tau, double q)
{
    if (!std::isfinite(dt) || dt < 0 || !std::isfinite(tau) || tau <= 0 ||
        !std::isfinite(q) || q < 0)
        throw std::invalid_argument("Singer 要求有限的非负步长、非负谱密度和正时间常数");

    // 只在短区间上积分，长步长用 Q(2h) = F(h) Q(h) F(h)ᵀ + Q(h) 逐次合并。
    double h = dt;
    int halves = 0;
    while (h / tau > 0.125)
    {
        h *= 0.5;
        ++halves;
    }
    Eigen::Matrix3d noise = singer_noise(h, tau, q);
    for (int i = 0; i < halves; ++i)
    {
        Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
        F(0, 1) = h;
        F.col(2) = response(h, tau);
        noise = F * noise * F.transpose() + noise;
        h *= 2;
    }
    return {dt, response(dt, tau), noise};
}
} // namespace vision::motion
