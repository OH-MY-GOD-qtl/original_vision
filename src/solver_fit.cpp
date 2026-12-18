#include "solver.hpp"
#include "angle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Cholesky>
#include <opencv2/calib3d.hpp>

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
    return project(xyz, plate_rotation(yaw));
}

std::array<cv::Point2f, 4> Solver::project(const Eigen::Vector3d &xyz,
                                           const Eigen::Matrix3d &rotation) const
{
    const auto pixels = project_points(xyz, rotation, nullptr);
    std::array<cv::Point2f, 4> corners;
    std::copy(pixels.begin(), pixels.end(), corners.begin());
    return corners;
}

double Solver::reproj_error(const Armor &armor) const
{
    const auto pixels = project(armor.xyz, armor.yaw);
    double error = 0.0;
    for (size_t i = 0; i < pixels.size(); ++i)
        error = std::max(error, cv::norm(pixels[i] - armor.corners[i]));
    return error;
}

// Gauss-Newton，八个像素分量拟合世界系 [x,y,z,yaw]。只接受代价下降的步
bool Solver::refine(const Armor &armor, Eigen::Vector4d &state, Eigen::Matrix4d &covariance) const
{
    constexpr int max_iterations = 8;
    double best_cost = std::numeric_limits<double>::infinity();
    double worst = best_cost;
    Eigen::Vector4d trial = state;
    Eigen::LDLT<Eigen::Matrix4d> factor;
    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
        const Eigen::Matrix3d rotation = plate_rotation(trial(3));
        cv::Mat jacobian;
        const auto pixels = project_points(trial.head<3>(), rotation, &jacobian);
        if (pixels.empty())
            break;

        double max_distance = 0.0;
        Eigen::Matrix<double, 8, 1> residual;
        Eigen::Matrix<double, 8, 4> J;
        for (int i = 0; i < 4; ++i)
        {
            const auto &p = model_[i];
            const Eigen::Vector3d offset = rotation * Eigen::Vector3d(p.x, p.y, p.z);
            const Eigen::Vector3d tangent = Eigen::Vector3d::UnitY().cross(offset);
            const auto delta = cv::Point2d(armor.corners[i]) - pixels[i];
            residual.segment<2>(2 * i) << delta.x, delta.y;
            max_distance = std::max(max_distance, cv::norm(delta));

            // OpenCV 平移三列即像素对相机系点的导数，右乘世界到相机的旋转
            for (int row : {2 * i, 2 * i + 1})
            {
                const Eigen::Map<const Eigen::RowVector3d> d(jacobian.ptr<double>(row) + 3);
                J.row(row).head<3>() = d * camera_to_world_.linear().transpose();
                J(row, 3) = J.row(row).head<3>().dot(tangent);
            }
        }

        const double cost = residual.squaredNorm();
        if (!(cost < best_cost) || !J.allFinite())
            break;
        state = trial;
        best_cost = cost;
        worst = max_distance;
        factor.compute(J.transpose() * J);
        if (factor.info() != Eigen::Success || !factor.isPositive() ||
            factor.rcond() <= std::numeric_limits<double>::epsilon())
            return false;
        const Eigen::Vector4d step = factor.solve(J.transpose() * residual);
        if (!step.allFinite())
            return false;
        if (step.norm() <= 1e-9)
            break;
        trial += step;
    }

    if (worst > max_error_)
        return false;
    // 8 个分量减 4 个自由度，拟合残差过大时上调像素方差
    const double variance = std::max(corner_sigma_ * corner_sigma_, best_cost / 4);
    covariance = factor.solve(Eigen::Matrix4d::Identity()) * variance;
    return covariance.allFinite();
}

} // namespace vision
