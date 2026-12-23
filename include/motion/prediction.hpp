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

// CV 只传播原 11 维。按需另存 [ax, ay, az, α] 及其与原状态的交叉协方差。
using Cross = Eigen::Matrix<double, StateSize, 4>;
struct Estimate
{
    State x = State::Zero();
    Covariance P = Covariance::Identity();
    Eigen::Vector4d acceleration = Eigen::Vector4d::Zero();
    Cross cross = Cross::Zero();
    Eigen::Matrix4d variance = Eigen::Matrix4d::Zero();
};

// 单轴 [位置, 速度, 加速度] 或 [相位, 角速度, 角加速度] 的一步预测。
// 前两列为 [1,0,0] 和 [dt,1,0]，第三列给出当前加速度对下一帧的贡献。
struct AxisStep
{
    double dt;
    Eigen::Vector3d acceleration;
    Eigen::Matrix3d noise;
};

// dt 和相关时间 tau 单位为秒。q 为连续白噪声谱密度，CV 用加速度，CA、Singer 用加加速度。
AxisStep cv_step(double dt, double q);
AxisStep ca_step(double dt, double q);
AxisStep singer_step(double dt, double tau, double q);

// 三个平移轴共用 linear，自转用 angular。两部分同时传播，几何量恒定。
void predict(Estimate &estimate, const AxisStep &linear, const AxisStep &angular);

// Tracker 现有组合，平移和自转采用同一类运动假设。
void predict_cv(Estimate &estimate, double dt, double linear_noise, double angular_noise);
void predict_ca(Estimate &estimate, double dt, double linear_jerk, double angular_jerk);

} // namespace vision::motion
