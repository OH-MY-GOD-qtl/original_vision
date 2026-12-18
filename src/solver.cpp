#include "solver.hpp"
#include "angle.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

// 灯条中轴线四端点，单位 m，左上 右上 右下 左下。竖直板为 90°，上边缘后仰为正
std::vector<cv::Point3d> model_points(const YAML::Node &yaml)
{
    const double x = yaml["lightbar_gap"].as<double>() / 2000.0;
    const double h = yaml["lightbar_length"].as<double>() / 2000.0;
    const double tilt = (yaml["armor_tilt_deg"].as<double>() - 90.0) * vision::deg2rad;
    const double y = h * std::cos(tilt);
    const double z = h * std::sin(tilt);
    if (!(x > 0 && h > 0 && std::abs(tilt) < vision::pi / 2 && std::isfinite(x) &&
          std::isfinite(h)))
        throw std::invalid_argument("灯条间距、长度和竖直投影必须为正");
    return {{-x, -y, z}, {x, -y, z}, {x, y, -z}, {-x, y, -z}};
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

bool Solver::initial_pose(const Armor &armor, Eigen::Vector4d &state) const
{
    const std::vector<cv::Point2d> pixels(armor.corners.begin(), armor.corners.end());
    std::vector<cv::Vec3d> rotations, translations;
    cv::solvePnPGeneric(model_, pixels, camera_matrix_, distort_coeffs_, rotations, translations,
                        false, cv::SOLVEPNP_IPPE);

    // 倾角已写入模型点，理想的模型系 → 世界系只剩绕 y 轴旋转。
    // 双解都能贴合像素时，取模型 +y 与世界向下方向最一致的一支。
    double best = 0.0;
    for (size_t i = 0; i < rotations.size(); ++i)
    {
        if (!cv::checkRange(rotations[i]) || !cv::checkRange(translations[i]))
            continue;
        cv::Matx33d rotation;
        cv::Rodrigues(rotations[i], rotation);
        const auto &t = translations[i];
        const auto visible = [&](const cv::Point3d &p)
        { return (rotation * cv::Vec3d(p.x, p.y, p.z))[2] + t[2] > 0; };
        if (!std::all_of(model_.begin(), model_.end(), visible))
            continue;

        Eigen::Matrix3d camera_rotation;
        cv::cv2eigen(rotation, camera_rotation);
        const Eigen::Matrix3d world = camera_to_world_.linear() * camera_rotation;
        if (!world.allFinite() || world(1, 1) <= best)
            continue;
        best = world(1, 1);
        state.head<3>() = camera_to_world_ * Eigen::Vector3d(t.val);
        state(3) = angles_of(-world.col(2)).x(); // 模型 +z 向内，取反得到朝外法线
    }
    return best > 0 && state.allFinite();
}

void Solver::solve(Armor &armor) const
{
    armor.solved = false;
    armor.xyz.setZero();
    armor.yaw = 0.0;
    armor.covariance.setZero();
    if (!valid_corners(armor.corners))
        return;

    Eigen::Vector4d state;
    Eigen::Matrix4d covariance;
    if (!initial_pose(armor, state) || !refine(armor, state, covariance))
        return;

    armor.xyz = state.head<3>();
    armor.yaw = std::remainder(state(3), 2 * pi);
    armor.covariance = covariance;
    armor.solved = true;
}

} // namespace vision
