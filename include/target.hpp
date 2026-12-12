#pragma once

#include <cmath>

#include <Eigen/Core>

#include "angle.hpp"

namespace vision
{

// 跟踪结果：目标绕竖直轴旋转，装甲板绕中心做圆周运动，全为世界系
struct Target
{
    Eigen::Vector3d center = Eigen::Vector3d::Zero();       // 旋转中心
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();     // 中心速度
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero(); // 中心加速度，世界系
    double radius = 0.0;                                    // 板到中心的水平距离，m
    double theta = 0.0;                                     // 第一块板的方位角，rad，正为向右
    double omega = 0.0;                                     // 旋转角速度，rad/s，正为向右转
    int count = 1;                                          // 装甲板数量，沿圆均布

    Eigen::Vector3d armor(double t, int i = 0) const;           // 第 i 块板 t 秒后的位置
    Eigen::Vector3d armor_velocity(double t, int i = 0) const;  // 第 i 块板 t 秒后的速度
    double armor_yaw(double t, int i = 0) const;                // 第 i 块板 t 秒后的朝向
    Eigen::Matrix3d armor_rotation(double t, int i = 0) const;  // 第 i 块板 t 秒后的完整姿态
};

// 相邻两块板的夹角，rad
inline double plate_spacing(int count) { return 2 * pi / count; }

inline double Target::armor_yaw(double t, int i) const
{
    return theta + omega * t + i * plate_spacing(count);
}

inline Eigen::Vector3d Target::armor(double t, int i) const
{
    const double a = armor_yaw(t, i);
    const Eigen::Vector3d local = radius * Eigen::Vector3d(std::sin(a), 0.0, std::cos(a));
    return center + velocity * t + 0.5 * acceleration * t * t + local; // 圆盘永远水平
}

inline Eigen::Vector3d Target::armor_velocity(double t, int i) const
{
    const double a = armor_yaw(t, i);
    const Eigen::Vector3d local = radius * omega * Eigen::Vector3d(std::cos(a), 0.0, -std::sin(a));
    return velocity + acceleration * t + local;
}

inline Eigen::Matrix3d Target::armor_rotation(double t, int i) const
{
    return plate_rotation(armor_yaw(t, i));
}

} // namespace vision
