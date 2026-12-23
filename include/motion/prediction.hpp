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

// 板心和角度观测通过交叉协方差 cross 修正加速度
struct Estimate
{
    State x = State::Zero();                                // 圆心、速度、相位、角速度和几何量
    Covariance P = Covariance::Identity();                  // 11 维主状态协方差
    Eigen::Vector4d acceleration = Eigen::Vector4d::Zero(); // [ax, ay, az, α]，m/s² 和 rad/s²
    Cross cross = Cross::Zero();                            // 主状态与加速度的交叉协方差，11×4
    Eigen::Matrix4d variance = Eigen::Matrix4d::Zero();     // 加速度协方差，4×4
};

// 单轴 [位置, 速度, 加速度] 或 [相位, 角速度, 角加速度] 的一步预测。
// 前两列为 [1,0,0] 和 [dt,1,0]，第三列给出当前加速度对下一帧的贡献。
struct AxisStep
{
    double dt;                    // 预测步长，s
    Eigen::Vector3d acceleration; // 转移矩阵第三列，CA 为 [dt²/2, dt, 1]
    Eigen::Matrix3d noise;        // 该步离散过程噪声协方差 Q
};

// dt 为步长，tau 为加速度相关时间，单位均为 s。q 为连续白噪声谱密度
AxisStep cv_step(double dt, double q);                 // 匀速，q 为加速度谱密度
AxisStep ca_step(double dt, double q);                 // 匀加速，q 为加加速度谱密度
AxisStep singer_step(double dt, double tau, double q); // 加速度均值按 exp(-dt/tau) 衰减，q 同 CA

// 三个平移轴共用 linear，自转用 angular，步长须相同。几何量恒定，交叉协方差随状态传播
void predict(Estimate &estimate, const AxisStep &linear, const AxisStep &angular);

// 离线对照实验的快捷接口，平移和自转共用同一类运动方程。
void predict_cv(Estimate &estimate, double dt, double linear_noise, double angular_noise);
void predict_ca(Estimate &estimate, double dt, double linear_jerk, double angular_jerk);

} // namespace vision::motion
