#include "motion/prediction.hpp"

#include <stdexcept>

namespace vision::motion
{
void predict(Estimate &e, const AxisStep &linear, const AxisStep &angular)
{
    if (linear.dt != angular.dt)
        throw std::invalid_argument("平移和自转预测步长必须一致");

    Covariance F = Covariance::Identity(), Q = Covariance::Zero();
    Cross B = Cross::Zero(), Qxa = Cross::Zero();
    Eigen::Vector4d decay, Qaa;
    for (int i = 0; i < 4; ++i)
    {
        const auto &step = i == 3 ? angular : linear;
        const int p = i == 3 ? Theta : i;
        const int v = i == 3 ? Omega : i + 3;
        F(p, v) = step.dt;
        B(p, i) = step.acceleration[0];
        B(v, i) = step.acceleration[1];
        decay[i] = step.acceleration[2];
        Q(p, p) = step.noise(0, 0);
        Q(p, v) = Q(v, p) = step.noise(0, 1);
        Q(v, v) = step.noise(1, 1);
        Qxa(p, i) = step.noise(0, 2);
        Qxa(v, i) = step.noise(1, 2);
        Qaa[i] = step.noise(2, 2);
    }

    // 两部分均为 CV 时只传播 11 维状态。
    if (linear.acceleration.isZero(0) && angular.acceleration.isZero(0))
    {
        e.x = F * e.x;
        e.P = F * e.P * F.transpose() + Q;
        e.acceleration.setZero();
        e.cross.setZero();
        e.variance.setZero();
        return;
    }

    // 联合转移 [F B; 0 D]。CV 对应的列和衰减系数为零，只清除该轴的加速度。
    const auto D = decay.asDiagonal();
    const Cross propagated = F * e.cross;
    const Covariance coupling = propagated * B.transpose();
    e.x = F * e.x + B * e.acceleration;
    e.acceleration = decay.cwiseProduct(e.acceleration);
    e.P = F * e.P * F.transpose() + coupling + coupling.transpose() +
          B * e.variance * B.transpose() + Q;
    e.cross = (propagated + B * e.variance) * D + Qxa;
    e.variance = D * e.variance * D;
    e.variance.diagonal() += Qaa;
}
} // namespace vision::motion
