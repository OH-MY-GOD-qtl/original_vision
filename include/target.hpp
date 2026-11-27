#pragma once

#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace vision
{

// 跟踪结果：目标绕竖直轴旋转，装甲板绕中心做圆周运动，全为世界系
struct Target
{
    Eigen::Vector3d center = Eigen::Vector3d::Zero();   // 旋转中心
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero(); // 中心速度
    double radius = 0.0;                                // 板到中心的水平距离，m
    double theta = 0.0;                                 // 第一块板的方位角，rad，正为向右
    double omega = 0.0;                                 // 旋转角速度，rad/s，正为向右转
    int count = 1;                                      // 装甲板数量，沿圆均布
    // 机体 → 世界系，圆坐在机体的 x-z 平面上；单位阵即圆水平，Tracker 目前恒为单位阵
    Eigen::Matrix3d body_rotation = Eigen::Matrix3d::Identity();

    Eigen::Vector3d armor(double t, int i = 0) const;           // 第 i 块板 t 秒后的位置
    Eigen::Vector3d armor_velocity(double t, int i = 0) const;  // 第 i 块板 t 秒后的速度
    double armor_yaw(double t, int i = 0) const;                // 第 i 块板 t 秒后的朝向
    Eigen::Matrix3d armor_rotation(double t, int i = 0) const;  // 第 i 块板 t 秒后的完整姿态
};

// 相邻两块板的夹角，rad
inline double plate_spacing(int count) { return 2 * 3.14159265358979323846 / count; }

inline double Target::armor_yaw(double t, int i) const
{
    return theta + omega * t + i * plate_spacing(count);
}

inline Eigen::Vector3d Target::armor(double t, int i) const
{
    const double a = armor_yaw(t, i);
    const Eigen::Vector3d local = radius * Eigen::Vector3d(std::sin(a), 0.0, std::cos(a));
    return center + velocity * t + body_rotation * local; // 圆盘随机体一起倾斜
}

inline Eigen::Vector3d Target::armor_velocity(double t, int i) const
{
    const double a = armor_yaw(t, i);
    const Eigen::Vector3d local = radius * omega * Eigen::Vector3d(std::cos(a), 0.0, -std::sin(a));
    return velocity + body_rotation * local;
}

inline Eigen::Matrix3d Target::armor_rotation(double t, int i) const
{
    const double a = armor_yaw(t, i) + 3.14159265358979323846; // 模型 +z 指向板内
    return body_rotation * Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY()).toRotationMatrix();
}

} // namespace vision
