#include "motion/prediction.hpp"

namespace vision::motion
{

void predict_ca(Estimate &e, double dt, double linear_jerk, double angular_jerk)
{
    // 增广状态转移为 [F B; 0 I]，按块传播白噪声 jerk 的积分协方差。
    Covariance F = Covariance::Identity(), Q = Covariance::Zero();
    Cross B = Cross::Zero(), Qxa = Cross::Zero();
    Eigen::Matrix4d Qaa = Eigen::Matrix4d::Zero();
    const double t2 = dt * dt, t3 = t2 * dt;
    for (int i = 0; i < 4; ++i)
    {
        const int p = i == 3 ? Theta : i;
        const int v = i == 3 ? Omega : i + 3;
        const double q = i == 3 ? angular_jerk : linear_jerk;
        F(p, v) = dt;
        B(p, i) = t2 / 2;
        B(v, i) = dt;
        Q(p, p) = q * t3 * t2 / 20;
        Q(p, v) = Q(v, p) = q * t2 * t2 / 8;
        Q(v, v) = q * t3 / 3;
        Qxa(p, i) = q * t3 / 6;
        Qxa(v, i) = q * t2 / 2;
        Qaa(i, i) = q * dt;
    }
    const Cross propagated = F * e.cross;
    const Covariance coupling = propagated * B.transpose();
    e.x = F * e.x + B * e.acceleration;
    e.P = F * e.P * F.transpose() + coupling + coupling.transpose() +
          B * e.variance * B.transpose() + Q;
    e.cross = propagated + B * e.variance + Qxa;
    e.variance += Qaa;
}

} // namespace vision::motion
