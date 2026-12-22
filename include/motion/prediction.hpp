#pragma once

#include <Eigen/Core>

namespace vision::motion
{

// [cx cy cz vx vy vz theta omega r0 r1 dy]
enum
{
    Theta = 6,
    Omega,
    R0,
    R1,
    Dy,
    StateSize
};
using State = Eigen::Matrix<double, StateSize, 1>;
using Covariance = Eigen::Matrix<double, StateSize, StateSize>;

// CV 只传播原 11 维。CA 另存 [ax, ay, az, α] 及其与原状态的交叉协方差。
using Cross = Eigen::Matrix<double, StateSize, 4>;
struct Estimate
{
    State x = State::Zero();
    Covariance P = Covariance::Identity();
    Eigen::Vector4d acceleration = Eigen::Vector4d::Zero();
    Cross cross = Cross::Zero();
    Eigen::Matrix4d variance = Eigen::Matrix4d::Zero();
};

// dt 单位为秒。平移和自转分别传入连续白噪声谱密度，CV 用加速度，CA 用加加速度。
void predict_cv(Estimate &estimate, double dt, double linear_noise, double angular_noise);
void predict_ca(Estimate &estimate, double dt, double linear_jerk, double angular_jerk);

} // namespace vision::motion
