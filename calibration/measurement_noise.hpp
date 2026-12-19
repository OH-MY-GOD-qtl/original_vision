#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "angle.hpp"
#include "armor.hpp"

namespace vision
{

// 固定相机、单块静止板。只估计重复测量的随机误差，常量偏置无法从该数据中辨识。
struct NoiseEstimate
{
    size_t retained;
    double lateral, depth, yaw; // 扣除解算协方差后的额外方差，m²、m²、rad²
};

inline std::optional<NoiseEstimate> estimate_noise(const std::vector<ArmorPose> &samples,
                                                    double max_yaw_error)
{
    double s = 0, c = 0;
    for (const auto &a : samples)
    {
        s += std::sin(a.yaw);
        c += std::cos(a.yaw);
    }
    const double yaw = std::atan2(s, c);
    Eigen::Vector4d mean = Eigen::Vector4d::Zero();
    Eigen::Matrix4d scatter = Eigen::Matrix4d::Zero(), modeled = Eigen::Matrix4d::Zero();
    Eigen::Vector3d direction = Eigen::Vector3d::Zero();
    size_t count = 0;
    for (const auto &a : samples)
    {
        const double angle = std::remainder(a.yaw - yaw, 2 * pi);
        if (std::abs(angle) > max_yaw_error)
            continue; // 剔除明显的镜像分支
        Eigen::Vector4d value;
        value << a.xyz, angle;
        const Eigen::Vector4d delta = value - mean;
        mean += delta / ++count;
        scatter += delta * (value - mean).transpose();
        modeled += a.covariance;
        direction += a.ray();
    }
    if (count < 2 || direction.norm() < 1e-9)
        return std::nullopt;
    direction.normalize();
    const Eigen::Matrix4d extra = scatter / (count - 1) - modeled / count;
    if (!extra.allFinite() || !direction.allFinite())
        return std::nullopt;
    const double depth = direction.dot(extra.topLeftCorner<3, 3>() * direction);
    const double lateral = (extra.topLeftCorner<3, 3>().trace() - depth) / 2;
    return NoiseEstimate{count, std::max(0., lateral), std::max(0., depth),
                         std::max(0., extra(3, 3))};
}
} // namespace vision
