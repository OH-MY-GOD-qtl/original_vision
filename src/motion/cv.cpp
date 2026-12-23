#include "motion/prediction.hpp"

namespace vision::motion
{
AxisStep cv_step(double dt, double q)
{
    AxisStep step{dt, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero()};
    step.noise(0, 0) = q * dt * dt * dt / 3;
    step.noise(0, 1) = step.noise(1, 0) = q * dt * dt / 2;
    step.noise(1, 1) = q * dt;
    return step;
}

void predict_cv(Estimate &e, double dt, double linear_noise, double angular_noise)
{
    predict(e, cv_step(dt, linear_noise), cv_step(dt, angular_noise));
}
} // namespace vision::motion
