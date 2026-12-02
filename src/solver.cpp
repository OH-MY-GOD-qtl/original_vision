#include "solver.hpp"
#include "angle.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

// 装甲板四角：灯条中轴线端点，单位 m，y 朝下，左上 右上 右下 左下
// tilt 是板面相对竖直的倾角，上边缘后仰时为正
std::vector<cv::Point3f> model_points(double gap_m, double length_m, double tilt)
{
    const auto hx = static_cast<float>(gap_m / 2);
    const auto hy = static_cast<float>(length_m / 2);
    const auto c = static_cast<float>(std::cos(tilt));
    const auto s = static_cast<float>(std::sin(tilt));
    return {{-hx, -hy * c, hy * s},
            {hx, -hy * c, hy * s},
            {hx, hy * c, -hy * s},
            {-hx, hy * c, -hy * s}};
}

} // namespace

namespace vision
{

Solver::Solver(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path); // 缺少配置项或类型错误会抛异常

    auto k = yaml["camera_matrix"].as<std::vector<double>>();
    auto d = yaml["distort_coeffs"].as<std::vector<double>>();
    camera_matrix_ = cv::Mat(3, 3, CV_64F, k.data()).clone();
    distort_coeffs_ = cv::Mat(1, static_cast<int>(d.size()), CV_64F, d.data()).clone();

    const double gap_m = yaml["lightbar_gap"].as<double>() / 1000.0;
    const double length_m = yaml["lightbar_length"].as<double>() / 1000.0;
    // 配置按「板面与地面夹角」给，竖直是 90，减掉 90 才是相对竖直的后仰角
    const double tilt = (yaml["armor_tilt_deg"].as<double>() - 90.0) * deg2rad;
    model_ = model_points(gap_m, length_m, tilt);

    // 手眼：先绕光轴 roll，再绕 +x 抬头 pitch，最后绕 +y 偏右 yaw
    const double yaw = yaml["handeye_yaw_deg"].as<double>() * deg2rad;
    const double pitch = yaml["handeye_pitch_deg"].as<double>() * deg2rad;
    const double roll = yaml["handeye_roll_deg"].as<double>() * deg2rad;
    R_camera2gimbal_ = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()) *
                       Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()) *
                       Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ());

    const auto offset = yaml["handeye_offset_mm"].as<std::vector<double>>();
    t_camera2gimbal_ = Eigen::Vector3d(offset[0], offset[1], offset[2]) / 1000.0;
    // 两轴异面偏置，加在内关节旋转之外，不随 pitch 转
    const auto axis_offset = yaml["pitch_axis_offset_mm"].as<std::vector<double>>();
    t_pitch_axis_ = Eigen::Vector3d(axis_offset[0], axis_offset[1], axis_offset[2]) / 1000.0;
}

void Solver::set_attitude(double yaw, double pitch)
{
    R_yaw_ = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY());
    R_pitch_ = Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()); // pitch 正为向上
}

void Solver::solve(Armor &armor)
{
    const std::vector<cv::Point2f> image_points(armor.corners.begin(), armor.corners.end());

    cv::Mat rvec, tvec;
    if (!cv::solvePnP(model_, image_points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
                      cv::SOLVEPNP_IPPE))
        return; // 解算失败，solved 保持 false

    const Eigen::Vector3d p_camera(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    const Eigen::Vector3d p_pitch = R_camera2gimbal_ * p_camera + t_camera2gimbal_; // 相机系 → 俯仰系
    // 俯仰系 → 世界系，云台转动时静止目标坐标不变
    armor.xyz = R_yaw_ * (R_pitch_ * p_pitch + t_pitch_axis_);

    // 板面朝向只要旋转的第三列：模型 +z 指向板内，取负才是朝外
    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);
    const Eigen::Vector3d n_camera(-rotation.at<double>(0, 2), -rotation.at<double>(1, 2),
                                   -rotation.at<double>(2, 2));
    const Eigen::Vector3d n_world = R_yaw_ * (R_pitch_ * (R_camera2gimbal_ * n_camera));
    armor.yaw = std::atan2(n_world.x(), n_world.z());

    armor.solved = true;
}

std::array<cv::Point2f, 4> Solver::project(const Eigen::Vector3d &xyz, double yaw) const
{
    return project(xyz, plate_rotation(yaw));
}

std::array<cv::Point2f, 4> Solver::project(
    const Eigen::Vector3d &xyz, const Eigen::Matrix3d &rotation) const
{
    std::vector<cv::Point3f> points;
    for (const auto &p : model_)
    {
        const Eigen::Vector3d p_world = xyz + rotation * Eigen::Vector3d(p.x, p.y, p.z);
        // 世界系 → yaw 系去偏置 → 俯仰系 → 相机系，hand-eye 的逆变换
        const Eigen::Vector3d p_pitch =
            R_pitch_.inverse() * (R_yaw_.inverse() * p_world - t_pitch_axis_);
        const Eigen::Vector3d p_camera =
            R_camera2gimbal_.transpose() * (p_pitch - t_camera2gimbal_);
        points.emplace_back(static_cast<float>(p_camera.x()), static_cast<float>(p_camera.y()),
                            static_cast<float>(p_camera.z()));
    }

    std::vector<cv::Point2f> pixels;
    const cv::Vec3d zero(0, 0, 0); // 点已在相机系，旋转和平移都填 0
    cv::projectPoints(points, zero, zero, camera_matrix_, distort_coeffs_, pixels);

    std::array<cv::Point2f, 4> corners;
    std::copy(pixels.begin(), pixels.end(), corners.begin());
    return corners;
}

double Solver::reproj_error(const Armor &armor) const
{
    const std::array<cv::Point2f, 4> reproj = project(armor.xyz, armor.yaw);
    double error = 0.0;
    for (size_t i = 0; i < 4; ++i)
        error = std::max(error, double(cv::norm(reproj[i] - armor.corners[i])));
    return error;
}

} // namespace vision
