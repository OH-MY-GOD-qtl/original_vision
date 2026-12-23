#include "motion/prediction.hpp"

#include <cmath>

namespace vision::motion
{
namespace
{
Eigen::Vector3d response(double t, double tau)
{
    const double v = -tau * std::expm1(-t / tau);
    return {tau * (t - v), v, std::exp(-t / tau)};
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
    return {dt, response(dt, tau), singer_noise(dt, tau, q)};
}
} // namespace vision::motion
