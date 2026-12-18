// 离线几何回归，使用项目配置，不打开相机、串口或显示窗口
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "angle.hpp"
#include "detector.hpp"
#include "solver.hpp"
#include "tracker.hpp"

namespace
{

using vision::Armor;
using vision::deg2rad;
using vision::pi;

void check(bool ok, const char *what)
{
    if (!ok)
        throw std::runtime_error(what);
}

void check_lightbars(const std::string &path)
{
    const auto config = YAML::LoadFile(path);
    check(config["detector"].as<std::string>() == "classic", "灯条回归配置须使用 classic");
    vision::Detector detector(path);
    const auto base = detector.params();

    // 纯色矩形的真实边界在明暗像素中心之间，单侧裁切要整板回退
    cv::Mat frame = cv::Mat::zeros(80, 160, CV_8UC3);
    const auto bgr = config["lightbar_bgr"];
    const cv::Scalar color(bgr[0].as<int>(), bgr[1].as<int>(), bgr[2].as<int>());
    for (const int x : {30, 110})
        cv::rectangle(frame, cv::Rect(x, 20, 7, 32), color, cv::FILLED);
    const auto fine = detector.detect(frame);
    check(fine.size() == 1, "未检出合成灯条");
    check(cv::norm(fine[0].corners[0] - cv::Point2f(33, 19.5f)) < 0.01 &&
              cv::norm(fine[0].corners[2] - cv::Point2f(113, 51.5f)) < 0.01,
          "半高边界偏移");

    const auto clipped = detector.detect(frame(cv::Rect(30, 0, 130, 80)));
    check(clipped.size() == 1 && clipped[0].corners[1].y == 20, "单侧越界未回退");

    auto params = base;
    params.refine_min_contrast = config["low_contrast_case"]["refine_min_contrast"].as<double>();
    detector.set_params(params);
    const auto weak = detector.detect(frame);
    check(weak.size() == 1 && weak[0].corners[0].y == 20, "对比度不足未回退");

    params = base;
    params.refine_radius_px = config["disabled_case"]["refine_radius_px"].as<int>();
    detector.set_params(params);
    const auto coarse = detector.detect(frame);
    check(coarse.size() == 1 && coarse[0].corners[0].y == 20, "关闭精修未保留粗角点");
}

void check_poses(vision::Solver &solver)
{
    for (double yaw : {-0.15, 0.0, 0.15})
        for (double pitch : {-0.08, 0.0, 0.08})
        {
            solver.set_attitude(yaw, pitch);
            for (double z : {1.5, 3.0, 5.0, 7.0})
                for (double angle : {-45., -15., 0., 30., 45.})
                {
                    const Eigen::Vector3d xyz(0.06, -0.12, z);
                    const double board = pi + angle * deg2rad;
                    Armor armor;
                    armor.corners = solver.project(xyz, board);
                    solver.solve(armor);
                    check(armor.solved, "无噪声样本解算失败");
                    check((armor.xyz - xyz).norm() < 1e-4, "世界坐标不一致");
                    check(std::abs(std::remainder(armor.yaw - board, 2 * pi)) < 1e-4,
                          "板面方向不一致");
                    check(armor.covariance.isApprox(armor.covariance.transpose()) &&
                              armor.covariance.llt().info() == Eigen::Success,
                          "测量协方差非对称正定");
                }
        }
}

void check_noisy_pose(vision::Solver &solver)
{
    solver.set_attitude(0, 0);
    const Eigen::Vector3d xyz(0, 0, 5);
    const double board = pi + 30 * deg2rad;
    const auto corners = solver.project(xyz, board);
    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0, 0.5f);
    std::vector<double> angles, positions;
    for (int i = 0; i < 1000; ++i)
    {
        Armor armor;
        armor.corners = corners;
        for (auto &point : armor.corners)
        {
            point.x += noise(rng);
            point.y += noise(rng);
        }
        solver.solve(armor);
        if (!armor.solved)
            continue;
        angles.push_back(std::abs(std::remainder(armor.yaw - board, 2 * pi)) / deg2rad);
        positions.push_back((armor.xyz - xyz).norm());
    }
    check(angles.size() >= 980, "有效样本过少");
    std::sort(angles.begin(), angles.end());
    std::sort(positions.begin(), positions.end());
    const size_t p90 = angles.size() * 9 / 10;
    std::printf("5m 30deg 0.5px 有效 %zu/1000，P90 %.2fdeg %.3fm\n", angles.size(), angles[p90],
                positions[p90]);
    check(angles[p90] < 7 && positions[p90] < 0.23, "带噪样本误差过大");
}

void check_invalid(vision::Solver &solver)
{
    Armor armor;
    const auto points = solver.project({0, 0, 3}, pi);
    armor.corners = points;
    solver.solve(armor);
    check(armor.solved, "有效输入解算失败");
    armor.corners[0] = armor.corners[1];
    solver.solve(armor);
    check(!armor.solved && armor.xyz.isZero(0) && armor.yaw == 0.0 && armor.covariance.isZero(0),
          "角点重合，残留上帧结果");
    armor.corners = points;
    armor.corners[0].x = std::numeric_limits<float>::quiet_NaN();
    solver.solve(armor);
    check(!armor.solved, "非有限角点通过");
    armor.corners = points;
    std::swap(armor.corners[1], armor.corners[3]);
    solver.solve(armor);
    check(!armor.solved, "反序角点通过");
    armor.corners = points;
    std::swap(armor.corners[1], armor.corners[2]);
    solver.solve(armor);
    check(!armor.solved, "自交角点通过");
    armor.corners = points;
    armor.corners[2].y += 20;
    solver.solve(armor);
    check(!armor.solved, "模型残差过大仍通过");
}

void check_covariance(vision::Solver &solver)
{
    Armor near, far;
    near.corners = solver.project({0, 0, 2}, pi);
    far.corners = solver.project({0, 0, 6}, pi);
    solver.solve(near);
    solver.solve(far);
    check(near.solved && far.solved, "远近板解算失败");
    check(far.covariance(2, 2) > 10 * near.covariance(2, 2) &&
              far.covariance(2, 2) > far.covariance(0, 0),
          "未区分深度和横向不确定度");

    // 整套相机与目标绕世界 y 轴同转，像素不变，协方差的主方向也应跟着转
    solver.set_attitude(pi / 2, 0);
    Armor turned = far;
    solver.solve(turned);
    Eigen::Matrix4d R = Eigen::Matrix4d::Identity();
    R.topLeftCorner<3, 3>() =
        Eigen::AngleAxisd(pi / 2, Eigen::Vector3d::UnitY()).toRotationMatrix();
    check(turned.solved && turned.covariance.isApprox(R * far.covariance * R.transpose(), 1e-6),
          "协方差没有转到世界系");
}

double tracker_response(const std::string &path, double variance)
{
    vision::Tracker tracker(path);
    Armor armor;
    armor.solved = true;
    armor.xyz = {0, 0, 3};
    armor.yaw = pi;
    const std::chrono::steady_clock::time_point t{};
    tracker.track({armor}, t);
    armor.xyz.z() += 0.1;
    armor.covariance(2, 2) = variance;
    const auto result = tracker.track({armor}, t + std::chrono::milliseconds(6));
    check(result.has_value(), "跟踪丢失");
    return result->armor(0).z() - 3;
}

} // namespace

int main(int argc, char *argv[])
{
    if (argc != 2 && argc != 3)
    {
        std::fprintf(stderr, "用法：geometry_test configs/auto_aim.yaml [configs/geometry_test.yaml]\n");
        return 1;
    }
    const std::string path = argv[1];
    vision::Solver solver(path);
    check_poses(solver);
    check_noisy_pose(solver);
    check_invalid(solver);
    check_covariance(solver);
    check_lightbars(argc == 3 ? argv[2] : "configs/geometry_test.yaml");
    check(tracker_response(path, 0) > tracker_response(path, 1), "未按观测协方差调整增益");
    return 0;
}
