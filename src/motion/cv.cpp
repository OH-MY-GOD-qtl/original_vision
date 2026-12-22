#include "motion/prediction.hpp"

namespace vision::motion
{

void predict_cv(Estimate &e, double dt, double linear_noise, double angular_noise)
{
    Covariance F = Covariance::Identity();
    Covariance Q = Covariance::Zero();
    const auto advance = [&](int pos, int vel, double q)
    {
        F(pos, vel) = dt;
        Q(pos, pos) = q * dt * dt * dt / 3;
        Q(pos, vel) = Q(vel, pos) = q * dt * dt / 2;
        Q(vel, vel) = q * dt;
    };
    for (int i = 0; i < 3; ++i)
        advance(i, i + 3, linear_noise);
    advance(Theta, Omega, angular_noise);
    e.x = F * e.x;
    e.P = F * e.P * F.transpose() + Q;
    e.acceleration.setZero();
    e.cross.setZero();
    e.variance.setZero();
}

} // namespace vision::motion
