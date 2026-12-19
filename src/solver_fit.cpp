#include "solver.hpp"
#include "angle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Cholesky>
#include <opencv2/calib3d.hpp>

namespace
{

std::array<cv::Point2f, 4> corners_of(const std::vector<cv::Point2d> &pixels)
{
    std::array<cv::Point2f, 4> corners;
    std::copy(pixels.begin(), pixels.end(), corners.begin());
    return corners;
}

} // namespace

namespace vision
{

// 先把角点变到相机系，再做带畸变的投影。求导时四个点都必须在相机前方
std::vector<cv::Point2d> Solver::project_points(const Eigen::Vector3d &xyz,
                                                const Eigen::Matrix3d &rotation,
                                                cv::Mat *jacobian) const
{
    const auto world_to_camera = camera_to_world_.inverse();
    std::vector<cv::Point3d> points;
    points.reserve(model_.size());
    for (const auto &p : model_)
    {
        const Eigen::Vector3d world = xyz + rotation * Eigen::Vector3d(p.x, p.y, p.z);
        const Eigen::Vector3d camera = world_to_camera * world;
        if (jacobian && !(camera.z() > 0))
            return {};
        points.emplace_back(camera.x(), camera.y(), camera.z());
    }

    // 顺时针绕向的叉积指向板内，背面假解不能用于测量
    if (jacobian && (points[1] - points[0]).cross(points[3] - points[0]).dot(points[0]) <= 0)
        return {};

    std::vector<cv::Point2d> pixels;
    const cv::Vec3d zero(0, 0, 0);
    cv::projectPoints(points, zero, zero, camera_matrix_, distort_coeffs_, pixels,
                      jacobian ? cv::OutputArray(*jacobian) : cv::noArray());
    return pixels;
}

std::array<cv::Point2f, 4> Solver::project(const Eigen::Vector3d &xyz, double yaw) const
{
    return project(xyz, yaw, nominal_pitch_, 0.0);
}

std::array<cv::Point2f, 4> Solver::project(const Eigen::Vector3d &xyz,
                                           const Eigen::Matrix3d &rotation) const
{
    const Eigen::AngleAxisd tilt(-nominal_pitch_, Eigen::Vector3d::UnitX());
    return corners_of(project_points(xyz, rotation * tilt, nullptr));
}

std::array<cv::Point2f, 4> Solver::project(const Eigen::Vector3d &xyz, double yaw, double pitch,
                                           double roll) const
{
    return corners_of(project_points(xyz, plate_rotation(yaw, pitch, roll), nullptr));
}

double Solver::reproj_error(const Armor &armor) const
{
    const auto pixels = project(armor.xyz, armor.yaw, armor.pitch, armor.roll);
    double error = 0.0;
    for (size_t i = 0; i < pixels.size(); ++i)
        error = std::max(error, cv::norm(pixels[i] - armor.corners[i]));
    return error;
}

// OpenCV 平移三列即像素对相机系点的导数。转到世界系后，角度列用转轴叉乘力臂
bool Solver::linearize(const Armor &armor, const Pose &pose, Residual &residual, Jacobian &J) const
{
    if (!pose.allFinite() || std::abs(pose(4)) >= pi / 2)
        return false; // 法线竖直时 yaw 与 roll 不可分
    const Eigen::Matrix3d rotation = plate_rotation(pose(3), pose(4), pose(5));
    cv::Mat jacobian;
    const auto pixels = project_points(pose.head<3>(), rotation, &jacobian);
    if (pixels.empty())
        return false;

    const Eigen::Vector3d pitch_axis = -plate_rotation(pose(3)).col(0);
    for (int i = 0; i < 4; ++i)
    {
        const auto delta = cv::Point2d(armor.corners[i]) - pixels[i];
        residual.segment<2>(2 * i) << delta.x, delta.y;
        const auto &p = model_[i];
        const Eigen::Vector3d offset = rotation * Eigen::Vector3d(p.x, p.y, p.z);
        Eigen::Matrix3d tangents;
        tangents.col(0) = Eigen::Vector3d::UnitY().cross(offset);
        tangents.col(1) = pitch_axis.cross(offset);
        tangents.col(2) = rotation.col(2).cross(offset);
        for (int row : {2 * i, 2 * i + 1})
        {
            const Eigen::Map<const Eigen::RowVector3d> d(jacobian.ptr<double>(row) + 3);
            J.row(row).head<3>() = d * camera_to_world_.linear().transpose();
            J.row(row).tail<3>() = J.row(row).head<3>() * tangents;
        }
    }
    return residual.allFinite() && J.allFinite();
}

// Gauss-Newton 只接受代价下降的步，倾角先验不参与拟合
bool Solver::refine(const Armor &armor, Fit &fit) const
{
    constexpr int max_iterations = 8; // 包含回溯尝试，保持最坏投影次数不变
    constexpr int max_backtracks = 3;
    int backtracks = 0;
    using Hessian = Eigen::Matrix<double, 6, 6>;
    Eigen::LDLT<Hessian> factor;
    Pose trial = fit.pose;
    fit.cost = std::numeric_limits<double>::infinity();
    double worst = fit.cost;
    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
        Residual residual;
        Jacobian J;
        const bool valid = linearize(armor, trial, residual, J);
        const double cost = valid ? residual.squaredNorm() : std::numeric_limits<double>::infinity();
        if (!(cost < fit.cost))
        {
            // 试探步越界或代价上升时缩短步长。保留上次接受点的正规矩阵和残差。
            if (!std::isfinite(fit.cost) || backtracks >= max_backtracks ||
                (trial - fit.pose).norm() <= 1e-9 || cost == fit.cost)
                break;
            trial = fit.pose + 0.5 * (trial - fit.pose);
            ++backtracks;
            continue;
        }
        backtracks = 0;
        fit.pose = trial;
        fit.cost = cost;
        const Eigen::Map<const Eigen::Matrix<double, 2, 4>> errors(residual.data());
        worst = errors.colwise().norm().maxCoeff();
        factor.compute(J.transpose() * J);
        if (factor.info() != Eigen::Success || !factor.isPositive() ||
            factor.rcond() <= std::numeric_limits<double>::epsilon())
            return false;
        const Pose step = factor.solve(J.transpose() * residual);
        if (!step.allFinite())
            return false;
        if (step.norm() <= 1e-9)
            break;
        trial += step;
    }

    if (worst > max_error_)
        return false;
    fit.max_error = worst;
    // 8 个像素分量减 6 个自由度。先解完整信息矩阵，再取四维边缘协方差
    const double variance = std::max(corner_sigma_ * corner_sigma_, fit.cost / 2);
    const Hessian covariance = factor.solve(Hessian::Identity()) * variance;
    fit.covariance = covariance.topLeftCorner<4, 4>();
    return covariance.allFinite();
}

} // namespace vision
