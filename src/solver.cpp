#include "solver.hpp"
#include "angle.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

// 以板心为原点，四个灯条端点在 z=0 平面。所有转动由位姿表达
std::vector<cv::Point3d> model_points(const YAML::Node &yaml)
{
    const double x = yaml["lightbar_gap"].as<double>() / 2000.0;
    const double y = yaml["lightbar_length"].as<double>() / 2000.0;
    if (!(x > 0 && y > 0 && std::isfinite(x) && std::isfinite(y)))
        throw std::invalid_argument("灯条间距和长度必须为正且有限");
    return {{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}};
}

Eigen::Vector3d offset_m(const YAML::Node &node)
{
    const auto v = node.as<std::array<double, 3>>();
    return Eigen::Vector3d(v[0], v[1], v[2]) / 1000.0;
}

} // namespace

namespace vision
{

Solver::Solver(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);
    auto k = yaml["camera_matrix"].as<std::array<double, 9>>();
    auto d = yaml["distort_coeffs"].as<std::vector<double>>();
    camera_matrix_ = cv::Mat(3, 3, CV_64F, k.data()).clone();
    distort_coeffs_ = cv::Mat(d, true);
    model_ = model_points(yaml);
    nominal_pitch_ = (yaml["armor_tilt_deg"].as<double>() - 90.0) * deg2rad;
    pitch_sigma_ = yaml["solver_pitch_sigma_deg"].as<double>() * deg2rad;
    if (!(std::abs(nominal_pitch_) < pi / 2 && pitch_sigma_ > 0 && std::isfinite(pitch_sigma_)))
        throw std::invalid_argument("标称倾角应在 0~180° 之间，倾角标准差必须为正且有限");
    corner_sigma_ = yaml["solver_corner_sigma_px"].as<double>();
    max_error_ = yaml["solver_max_error_px"].as<double>();
    if (!(corner_sigma_ > 0 && max_error_ > 0 && std::isfinite(corner_sigma_) &&
          std::isfinite(max_error_)))
        throw std::invalid_argument("角点标准差和重投影误差上限必须为正且有限");

    // 手眼：先绕光轴 roll，再绕 +x 抬头 pitch，最后绕 +y 偏右 yaw
    const double yaw = yaml["handeye_yaw_deg"].as<double>() * deg2rad;
    const double pitch = yaml["handeye_pitch_deg"].as<double>() * deg2rad;
    const double roll = yaml["handeye_roll_deg"].as<double>() * deg2rad;
    R_camera2gimbal_ = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()) *
                       Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()) *
                       Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ());
    t_camera2gimbal_ = offset_m(yaml["handeye_offset_mm"]);
    t_pitch_axis_ = offset_m(yaml["pitch_axis_offset_mm"]);
    set_attitude(0, 0);
}

void Solver::set_attitude(double yaw, double pitch)
{
    // 两轴异面偏置只随外关节转。一次合成，全帧正反投影共用
    const Eigen::AngleAxisd outer(yaw, Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd inner(pitch, Eigen::Vector3d::UnitX());
    camera_to_world_.linear() = outer * inner * R_camera2gimbal_;
    camera_to_world_.translation() = outer * (inner * t_camera2gimbal_ + t_pitch_axis_);
}

// 两支各自拟合后才用标称倾角消歧。用较好解的残差估计噪声，上限为配置值。
// 近乎无噪声时由重投影决定，避免先验覆盖清晰的透视信息。
bool Solver::prefer(const Fit &candidate, const Fit &best) const
{
    const double variance =
        std::min(corner_sigma_ * corner_sigma_, std::min(candidate.cost, best.cost) / 2);
    const auto score = [&](const Fit &fit)
    {
        const double deviation = (fit.pose(4) - nominal_pitch_) / pitch_sigma_;
        return fit.cost + variance * deviation * deviation;
    };
    return score(candidate) < score(best);
}

void Solver::solve(Armor &armor) const
{
    armor.solved = false;
    static_cast<ArmorPose &>(armor) = {};
    armor.alternative = {};
    armor.has_alternative = false;
    if (!valid_corners(armor.corners))
        return;

    const std::vector<cv::Point2d> pixels(armor.corners.begin(), armor.corners.end());
    std::vector<cv::Vec3d> rotations, translations;
    cv::solvePnPGeneric(model_, pixels, camera_matrix_, distort_coeffs_, rotations, translations,
                        false, cv::SOLVEPNP_IPPE);

    std::optional<Fit> best, other;
    for (size_t i = 0; i < rotations.size(); ++i)
    {
        if (!cv::checkRange(rotations[i]) || !cv::checkRange(translations[i]))
            continue;
        cv::Matx33d rotation;
        cv::Rodrigues(rotations[i], rotation);
        Eigen::Matrix3d camera_rotation;
        cv::cv2eigen(rotation, camera_rotation);

        Fit candidate;
        candidate.pose.head<3>() = camera_to_world_ * Eigen::Vector3d(translations[i].val);
        candidate.pose.tail<3>() = plate_angles(camera_to_world_.linear() * camera_rotation);
        if (!candidate.pose.allFinite() || !refine(armor, candidate))
            continue;
        if (!best)
            best = candidate;
        else if (prefer(candidate, *best))
        {
            other = best;
            best = candidate;
        }
        else
            other = candidate;
    }
    if (!best)
        return;

    const auto measurement = [this](const Fit &fit)
    {
        ArmorPose result;
        result.camera_origin = camera_to_world_.translation();
        result.xyz = fit.pose.head<3>();
        result.yaw = std::remainder(fit.pose(3), 2 * pi);
        result.pitch = fit.pose(4);
        result.roll = std::remainder(fit.pose(5), 2 * pi);
        result.covariance = fit.covariance;
        result.cost = fit.cost;
        result.max_error = fit.max_error;
        return result;
    };
    static_cast<ArmorPose &>(armor) = measurement(*best);
    armor.has_alternative = other.has_value();
    if (other)
        armor.alternative = measurement(*other);
    armor.solved = true;
}

} // namespace vision
