#include "motion/prediction.hpp"

namespace vision::motion
{
AxisStep ca_step(double dt, double q)
{
    const double t2 = dt * dt, t3 = t2 * dt;
    AxisStep step{dt, {t2 / 2, dt, 1}, Eigen::Matrix3d::Zero()};
    auto &noise = step.noise;
    noise(0, 0) = q * t3 * t2 / 20;
    noise(0, 1) = noise(1, 0) = q * t3 * dt / 8;
    noise(1, 1) = q * t3 / 3;
    noise(0, 2) = noise(2, 0) = q * t3 / 6;
    noise(1, 2) = noise(2, 1) = q * t2 / 2;
    noise(2, 2) = q * dt;
    return step;
}

void predict_ca(Estimate &e, double dt, double linear_jerk, double angular_jerk)
{
    predict(e, ca_step(dt, linear_jerk), ca_step(dt, angular_jerk));
}
} // namespace vision::motion
