#pragma once

#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace vision
{

// 视觉统一右手系，x 右、y 下、z 前。电控符号转换仅在 gimbal.cpp 的串口边界进行。
// yaw = atan2(x, z) 正为向右，pitch = -asin(y / |p|) 正为向上。

constexpr double pi = 3.14159265358979323846; // 全工程唯一的 π，别处不再出现 CV_PI 或字面量
constexpr double deg2rad = pi / 180.0;        // 度 → 弧度
constexpr double rad2deg = 180.0 / pi;        // 弧度 → 度

// 世界系角度 → 单位方向
inline Eigen::Vector3d direction_of(double yaw, double pitch)
{
    return {std::sin(yaw) * std::cos(pitch), -std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
}

// 世界系点 → yaw 与 pitch，与 direction_of 互逆
inline Eigen::Vector2d angles_of(const Eigen::Vector3d &p)
{
    return {std::atan2(p.x(), p.z()), -std::asin(p.y() / p.norm())};
}

// 装甲板法线朝向 → 模型系到世界系的旋转；模型 +z 指向板内，所以要多转 π
inline Eigen::Matrix3d plate_rotation(double yaw)
{
    const Eigen::AngleAxisd turn(yaw + pi, Eigen::Vector3d::UnitY());
    return turn.toRotationMatrix();
}

// 以竖直板为零俯仰。roll 绕板自身 +z 转，不改变朝外法线 -R.col(2)
inline Eigen::Matrix3d plate_rotation(double yaw, double pitch, double roll)
{
    return plate_rotation(yaw) * Eigen::AngleAxisd(-pitch, Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ());
}

// 板面法线给出 yaw、pitch。旋转矩阵第二行前两项为 cos(pitch) 乘 sin、cos(roll)
inline Eigen::Vector3d plate_angles(const Eigen::Matrix3d &rotation)
{
    const auto angles = angles_of(-rotation.col(2));
    return {angles.x(), angles.y(), std::atan2(rotation(1, 0), rotation(1, 1))};
}

} // namespace vision
