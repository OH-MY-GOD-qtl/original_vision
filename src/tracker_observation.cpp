#include "tracker.hpp"

#include <cmath>

#include <Eigen/Cholesky>

namespace vision
{

Eigen::Matrix4d Tracker::noise(const ArmorPose &armor) const
{
    Eigen::Matrix4d R = armor.covariance;
    const Eigen::Vector3d ray = armor.ray();
    R.diagonal().head<3>().array() += lateral_noise_;
    R.topLeftCorner<3, 3>() += (depth_noise_ - lateral_noise_) * ray * ray.transpose();
    R(3, 3) += yaw_noise_;
    return R;
}

Tracker::Observation Tracker::observe(const Estimate &estimate, const ArmorPose &armor, int i) const
{
    const auto &x = estimate.x;
    const auto &P = estimate.P;
    const double angle = x(motion::Theta) + i * plate_spacing();
    const double s = std::sin(angle), c = std::cos(angle);
    const int radius = motion::R0 + Target::group(i);
    Eigen::Vector4d residual;
    residual.head<3>() = armor.xyz - x.head<3>() -
        Eigen::Vector3d(x(radius) * s, Target::height_factor(i) * x(motion::Dy), x(radius) * c);
    residual(3) = std::remainder(armor.yaw - angle, 2 * pi);

    Eigen::Matrix<double, 4, motion::StateSize> H;
    H.setZero();
    H.block<3, 3>(0, 0).setIdentity();
    H(0, motion::Theta) = x(radius) * c;
    H(2, motion::Theta) = -x(radius) * s;
    H(3, motion::Theta) = 1.0;
    H(0, radius) = s;
    H(2, radius) = c;
    H(1, motion::Dy) = Target::height_factor(i);

    const Eigen::Matrix4d R = noise(armor);
    const Eigen::Matrix4d S = H * P * H.transpose() + R;
    return {residual, H, R, S};
}

bool Tracker::correct(Estimate &estimate, const ArmorPose &armor, int i, double &log_likelihood) const
{
    auto &x = estimate.x;
    auto &P = estimate.P;
    const auto [residual, H, R, S] = observe(estimate, armor, i);
    const auto factor = S.ldlt();
    if (factor.info() != Eigen::Success || (factor.vectorD().array() <= 0).any())
        return false;
    log_likelihood = -0.5 * (residual.dot(factor.solve(residual)) +
                             factor.vectorD().array().log().sum());
    if (!std::isfinite(log_likelihood))
        return false;
    const motion::Cross K = factor.solve(H * P).transpose();
    const motion::State next = x + K * residual;
    if (!next.allFinite() || std::abs(next(motion::R0) - radius_) > radius_tolerance_ ||
        std::abs(next(motion::R1) - radius_) > radius_tolerance_ ||
        std::abs(next(motion::Dy)) > max_dy_)
        return false;

    const motion::Covariance A = motion::Covariance::Identity() - K * H;
    const motion::Covariance posterior = A * P * A.transpose() + K * R * K.transpose();
    if (!posterior.allFinite())
        return false;
    // 观测不直接依赖加速度。交叉协方差严格为零时增益也为零，均值和方差不变。
    if (!estimate.cross.isZero(0))
    {
        const Eigen::Matrix4d gain = factor.solve(H * estimate.cross).transpose();
        const Eigen::Vector4d acceleration = estimate.acceleration + gain * residual;
        const Eigen::Matrix4d variance = estimate.variance - gain * S * gain.transpose();
        const motion::Cross cross = A * estimate.cross;
        if (!acceleration.allFinite() || !variance.allFinite() || !cross.allFinite() ||
            (variance.diagonal().array() < 0).any())
            return false;
        estimate.acceleration = acceleration;
        estimate.variance = (variance + variance.transpose()) * 0.5;
        estimate.cross = cross;
    }
    x = next;
    P = (posterior + posterior.transpose()) * 0.5;
    return true;
}

} // namespace vision
