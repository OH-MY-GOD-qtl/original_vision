#pragma once

#include <array>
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

// 配置中的三维偏移统一从 mm 转为 m。配置解析由调用模块负责。
inline Eigen::Vector3d offset_m(const std::array<double, 3> &mm)
{
    return Eigen::Vector3d(mm.data()) / 1000.0;
}

// pitch 轴系 → 局部世界系。两轴之间的偏移只随外层小 yaw 旋转。
inline Eigen::Isometry3d pitch_to_world(double yaw, double pitch, const Eigen::Vector3d &axis)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()));
    pose.translate(axis);
    pose.rotate(Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()));
    return pose;
}

// 相机 → pitch 轴系。安装旋转按 Ry(yaw) Rx(pitch) Rz(roll) 合成，光心偏移在父系中给出。
inline Eigen::Isometry3d camera_to_pitch(double yaw, double pitch, double roll,
                                         const Eigen::Vector3d &offset)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translate(offset);
    pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()));
    pose.rotate(Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()));
    pose.rotate(Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()));
    return pose;
}

// 装甲板法线朝向 → 模型系到世界系的旋转；模型 +z 指向板内，所以要多转 π
inline Eigen::Matrix3d plate_rotation(double yaw)
{
    return Eigen::AngleAxisd(yaw + pi, Eigen::Vector3d::UnitY()).toRotationMatrix();
}

// 以竖直板为零俯仰。roll 绕板自身 +z 转，不改变朝外法线 -R.col(2)
inline Eigen::Matrix3d tilt_plate(const Eigen::Matrix3d &rotation, double pitch, double roll = 0)
{
    return rotation * Eigen::AngleAxisd(-pitch, Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ());
}

inline Eigen::Matrix3d plate_rotation(double yaw, double pitch, double roll)
{
    return tilt_plate(plate_rotation(yaw), pitch, roll);
}

// 板面法线给出 yaw、pitch。旋转矩阵第二行前两项为 cos(pitch) 乘 sin、cos(roll)
inline Eigen::Vector3d plate_angles(const Eigen::Matrix3d &rotation)
{
    const auto angles = angles_of(-rotation.col(2));
    return {angles.x(), angles.y(), std::atan2(rotation(1, 0), rotation(1, 1))};
}

// 随云台转动的枪管轴线。只保存固定外参，姿态由调用方传入（rad），距离用 m。
struct BarrelGeometry
{
    Eigen::Vector3d axis;      // 小 yaw 零位时的 pitch 轴参考点
    Eigen::Vector3d muzzle;    // pitch 轴系中的枪口位置
    Eigen::Vector3d direction; // pitch 轴系中的枪管单位方向

    struct Ray
    {
        Eigen::Vector3d origin;
        Eigen::Vector3d direction;

        Eigen::Vector3d at(double distance) const { return origin + distance * direction; }
    };

    struct Solution
    {
        Eigen::Vector2d angles = Eigen::Vector2d::Zero();
        double distance = 0.0; // 枪口到点的距离，0 表示无有效前向解

        bool valid() const { return distance > 0.0; }
    };

    Ray ray(double yaw, double pitch) const;
    Solution solve(const Eigen::Vector3d &point) const;
};

inline BarrelGeometry::Ray BarrelGeometry::ray(double yaw, double pitch) const
{
    const auto pose = pitch_to_world(yaw, pitch, axis);
    return {pose * muzzle, pose.linear() * direction};
}

inline BarrelGeometry::Solution BarrelGeometry::solve(const Eigen::Vector3d &point) const
{
    // pitch 不改变 x。给定枪口距离 d，先由 x 约束确定 yaw 系中的目标深度。
    // 旋转不改变长度：|muzzle + d * direction|² = |目标 - pitch 轴|²。
    // 展开消去两侧的 x²，只有轴的 z 偏移项仍依赖上一次估计的深度。
    const double horizontal2 = point.x() * point.x() + point.z() * point.z();
    const double y = point.y() - axis.y();
    const Eigen::Vector3d base = muzzle + axis.x() * Eigen::Vector3d::UnitX();
    const double b = base.dot(direction);
    const double c = base.squaredNorm() - horizontal2 - y * y - axis.z() * axis.z();
    double d = 0.0;
    for (int i = 0; i < 16; ++i)
    {
        const Eigen::Vector3d local = muzzle + d * direction;
        const double x = axis.x() + local.x();
        if (!(horizontal2 > x * x))
            return {};
        const double depth = std::sqrt(horizontal2 - x * x);
        const double z = depth - axis.z();
        const double discriminant = b * b - c - 2 * axis.z() * depth;
        if (!(discriminant >= 0))
            return {};
        const double next = std::sqrt(discriminant) - b;
        if (!(next > 0 && std::isfinite(next)))
            return {};
        if (std::abs(next - d) < 1e-10)
        {
            const double yaw = std::atan2(point.x(), point.z()) - std::atan2(x, depth);
            const double pitch = std::atan2(local.y(), local.z()) - std::atan2(y, z);
            return {{std::remainder(yaw, 2 * pi), pitch}, next};
        }
        d = next;
    }
    return {}; // 迭代未收敛
}

} // namespace vision
