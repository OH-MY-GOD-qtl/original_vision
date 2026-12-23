#pragma once

#include <array>
#include <cmath>

#include <Eigen/Core>

#include "angle.hpp"

namespace vision
{

enum class TrackState
{
    Lost,
    Detecting,
    Tracking,
    TempLost
};

// 标准差来自当前状态协方差，几何和旋转分别判断。纯预测时保留不确定度。
struct TrackQuality
{
    std::array<double, 2> radius_sigma{}; // m
    double dy_sigma = 0.0;                // m
    double omega_sigma = 0.0;             // 滤波器估计的 omega 标准差，rad/s
    double ca_weight = 0.0;               // 平移 CA 权重，固定自转模型时仍只描述平移
    double angular_ca_weight = 0.0;       // 自转 CA 边缘概率
    double noise_scale = 1.0;             // 下一帧平移噪声倍率，follow 时也用于自转
    double nis = 0.0;                     // 本帧成功更新中的最大先验 NIS
    bool geometry_ready = false;
    bool rotation_ready = false;
    bool observed = false;
};

// 局部世界系随大 yaw 转动，y 向下。0 号是建轨时的参考板，后续换板不改变编号。
struct Target
{
    static constexpr int armor_count = 4;

    Eigen::Vector3d center = Eigen::Vector3d::Zero(); // 两组板高度的中点
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero(); // 圆心在局部世界系中的坐标变化率，m/s
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero(); // m/s²
    double alpha = 0.0; // 模型中的 dω/dt，rad/s²

    // 相位按局部世界系的 +y 轴右手定则计，从 +z 转向 +x 为正，可超出 [-π, π]。
    double theta = 0.0; // 从目标圆心指向 0 号板的水平径向角，rad
    double omega = 0.0; // 目标相对局部世界系绕自身竖轴的角速度估计 dθ/dt，rad/s

    std::array<double, 2> radii{}; // 0/2 号、1/3 号板的水平半径，m
    double dy = 0.0; // 奇数组 y 减偶数组 y，m

    TrackQuality quality;
    TrackState state = TrackState::Lost;
    double unseen_s = 0.0; // 距上次有效观测的时间

    static int group(int i) { return i % 2 != 0 ? 1 : 0; }
    static double height_factor(int i) { return group(i) ? 0.5 : -0.5; }
    Eigen::Vector3d armor(double t, int i = 0) const;
    Eigen::Vector3d armor_velocity(double t, int i = 0) const;
    double armor_yaw(double t, int i = 0) const;
    Eigen::Matrix3d armor_rotation(double t, int i = 0) const;
};

inline double plate_spacing() { return 2 * pi / Target::armor_count; }

inline double Target::armor_yaw(double t, int i) const
{
    return theta + omega * t + 0.5 * alpha * t * t + i * plate_spacing();
}

inline Eigen::Vector3d Target::armor(double t, int i) const
{
    const double a = armor_yaw(t, i);
    const double r = radii[group(i)];
    return center + velocity * t + 0.5 * acceleration * t * t +
           Eigen::Vector3d(r * std::sin(a), height_factor(i) * dy, r * std::cos(a));
}

inline Eigen::Vector3d Target::armor_velocity(double t, int i) const
{
    const double a = armor_yaw(t, i);
    return velocity + acceleration * t +
           radii[group(i)] * (omega + alpha * t) * Eigen::Vector3d(std::cos(a), 0.0, -std::sin(a));
}

inline Eigen::Matrix3d Target::armor_rotation(double t, int i) const
{
    return plate_rotation(armor_yaw(t, i));
}

} // namespace vision
