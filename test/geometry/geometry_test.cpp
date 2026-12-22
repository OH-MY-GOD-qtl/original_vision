// 离线几何回归，使用项目配置，不打开相机、串口或显示窗口
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include <Eigen/Cholesky>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "measurement_noise.hpp"
#include "angle.hpp"
#include "detector.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "tools/statistics.hpp"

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

void check_noise_estimate()
{
    std::vector<vision::ArmorPose> samples;
    check(!vision::estimate_noise(samples, pi / 4), "空数据给出噪声估计");
    for (int sign : {-1, 1})
    {
        vision::ArmorPose a;
        a.camera_origin = {0, 0, 1};
        a.xyz = {3 + sign * 0.1, sign * 0.02, 1};
        a.yaw = sign * (pi - 0.01);
        a.covariance(0, 0) = 0.001;
        samples.push_back(a);
    }
    samples.emplace_back().yaw = 0;
    const auto estimate = vision::estimate_noise(samples, pi / 4);
    check(estimate && estimate->retained == 2 && std::abs(estimate->yaw - 0.0002) < 1e-10 &&
              std::abs(estimate->lateral - 0.0004) < 1e-5 &&
              std::abs(estimate->depth - 0.019) < 1e-5,
          "视线方向、角度展开或模型协方差扣除错误");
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

// 直角旋转的独立真值，避免正反变换中相同的顺序错误互相抵消。
void check_transforms()
{
    const Eigen::Vector3d point(1, 2, 3);
    const auto joints = vision::pitch_to_world(pi / 2, pi / 2, {4, 5, 6});
    check(joints.translation().isApprox(Eigen::Vector3d(6, 5, -4)), "轴偏移应只随 yaw 旋转");
    check((joints * point).isApprox(Eigen::Vector3d(8, 2, -5)), "云台两轴旋转顺序错误");

    const auto camera = vision::camera_to_pitch(pi / 2, pi / 2, pi / 2, {4, 5, 6});
    check(camera.translation().isApprox(Eigen::Vector3d(4, 5, 6)), "安装角改变了光心位置");
    check((camera * point).isApprox(Eigen::Vector3d(5, 2, 8)), "相机安装旋转顺序错误");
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

// 固定板心，改变法线方向并绕法线自转。覆盖负仰角、竖直板、跨 ±π 和非零云台姿态
void check_full_pose(vision::Solver &solver)
{
    solver.set_attitude(0.12, -0.06);
    const Eigen::Vector3d xyz(0.08, -0.04, 2.0);
    for (double yaw : {pi - 0.4, pi, pi + 0.5})
        for (double pitch : {-15., 0., 12., 37.})
            for (double roll : {-25., 0., 20.})
            {
                const double p = pitch * deg2rad, r = roll * deg2rad;
                const auto rotation = vision::plate_rotation(yaw, p, r);
                check((-rotation.col(2)).isApprox(vision::direction_of(yaw, p)), "自转改变了法线");
                Armor armor;
                armor.corners = solver.project(xyz, yaw, p, r);
                solver.solve(armor);
                check(armor.solved && (armor.xyz - xyz).norm() < 1e-4, "六自由度位置恢复失败");
                check(std::abs(std::remainder(armor.yaw - yaw, 2 * pi)) < 1e-4 &&
                          std::abs(armor.pitch - p) < 1e-4 && std::abs(armor.roll - r) < 1e-4,
                      "板面姿态恢复失败");
                check(solver.reproj_error(armor) < 1e-3, "完整姿态重投影失败");
            }
}

void check_noisy_pose(vision::Solver &solver, double pitch, double roll)
{
    solver.set_attitude(0, 0);
    const Eigen::Vector3d xyz(0, 0, 5);
    const double board = pi + 30 * deg2rad;
    const auto corners = solver.project(xyz, board, pitch * deg2rad, roll * deg2rad);
    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0, 0.5f);
    std::vector<double> angles, pitches, rolls, positions;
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
        pitches.push_back(std::abs(armor.pitch / deg2rad - pitch));
        rolls.push_back(std::abs(armor.roll / deg2rad - roll));
        positions.push_back((armor.xyz - xyz).norm());
    }
    check(angles.size() >= 980, "有效样本过少");
    const auto count = angles.size();
    const double yaw90 = vision::percentile(std::move(angles), 90);
    const double pitch90 = vision::percentile(std::move(pitches), 90);
    const double roll90 = vision::percentile(std::move(rolls), 90);
    const double position90 = vision::percentile(std::move(positions), 90);
    std::printf("5m 30/%g/%gdeg 0.5px 有效 %zu/1000，P90 Y/P/R %.2f/%.2f/%.2fdeg %.3fm\n",
                pitch, roll, count, yaw90, pitch90, roll90, position90);
    check(yaw90 < 7 && pitch90 < 7 && roll90 < 3 && position90 < 0.23,
          "带噪样本误差过大");
}

// 正视竖直板的固定角点扰动，完整步遇到代价上升时曾停在 4.112 px²。
void check_backtrack(vision::Solver &solver)
{
    solver.set_attitude(0, 0);
    Armor a;
    a.corners = solver.project({0, 0, 5}, pi, 0, 0);
    const std::array<cv::Point2f, 4> offsets{{
        {-0.759766f, 0.515198f}, {0.699829f, 0.312927f},
        {-1.166992f, 1.722534f}, {0.314697f, -0.802979f}}};
    for (size_t i = 0; i < offsets.size(); ++i)
        a.corners[i] += offsets[i];
    solver.solve(a);
    check(a.solved && a.cost < 4.0 && a.covariance.llt().info() == Eigen::Success &&
              std::abs(a.max_error - solver.reproj_error(a)) < 1e-4,
          "回溯未降低残差或返回了试探点的拟合信息");
}

void check_invalid(vision::Solver &solver, double max_error)
{
    Armor armor;
    const auto points = solver.project({0, 0, 3}, pi);
    armor.corners = points;
    solver.solve(armor);
    check(armor.solved && armor.has_alternative && armor.cost >= 0 && armor.alternative.cost >= 0 &&
              std::abs(armor.max_error - solver.reproj_error(armor)) < 1e-4,
          "双解质量信息缺失");
    armor.corners[0] = armor.corners[1];
    armor.roll = 0.1;
    solver.solve(armor);
    check(!armor.solved && !armor.has_alternative && armor.cost == 0 && armor.max_error == 0 &&
              armor.pitch == 0 && armor.roll == 0 && armor.xyz.isZero(0) &&
              armor.yaw == 0.0 && armor.covariance.isZero(0),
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
    // 六自由度拟合会将单点偏差分摊到四角。保留 3px 门限下的 20px 用例，随门限扩大异常量
    armor.corners[2].y += static_cast<float>(std::max(20.0, 6 * max_error));
    check(vision::valid_corners(armor.corners), "异常样本应通过角点校验");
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

// 用 Solver 实际输出的四维协方差跑一次双板跟踪，覆盖相机姿态变化和不等帧间隔。
// 与单帧噪声测试使用相同的随机序列，另跑一条禁用备选解的轨迹作对照。
void check_noisy_track(vision::Solver &solver, const std::string &path, double sigma)
{
    solver.set_attitude(0, 0);
    for (double z : {3., 5., 6.})
    {
        vision::Tracker tracker(path), single(path);
        const double yaw = pi + 30 * deg2rad;
        const auto pixels = solver.project({0, 0, z}, yaw);
        std::mt19937 rng(123);
        std::normal_distribution<float> noise(0, sigma);
        std::vector<double> raw, filtered;
        int lost = 0, baseline = 0, alternate = 0, raw_errors = 0;
        for (int k = 0; k < 1000; ++k)
        {
            Armor a;
            a.corners = pixels;
            for (auto &p : a.corners)
            {
                p.x += noise(rng);
                p.y += noise(rng);
            }
            solver.solve(a);
            const auto error = [yaw](double value)
            { return std::abs(std::remainder(value - yaw, 2 * pi)) / deg2rad; };
            if (a.solved)
            {
                raw.push_back(error(a.yaw));
                raw_errors += raw.back() > 35;
            }
            const auto t = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(6 * k);
            const auto target = tracker.track({a}, t);
            alternate += tracker.stats().alternatives;
            a.has_alternative = false;
            const auto reference = single.track({a}, t);
            if (target)
                filtered.push_back(error(target->theta));
            lost += !target || target->state == vision::TrackState::TempLost;
            baseline += !reference || reference->state == vision::TrackState::TempLost;
        }
        check(raw.size() >= 980 && filtered.size() >= 980, "带噪板解算或跟踪中断");
        const double raw99 = vision::percentile(std::move(raw), 99);
        const double yaw99 = vision::percentile(std::move(filtered), 99);
        std::printf("%.0fm raw yaw>35° %d, P99 raw %.2f° tracked %.2f°, alt %d, lost %d -> %d/1000\n",
                    z, raw_errors, raw99, yaw99, alternate, baseline, lost);
        check(yaw99 < 8 && lost <= baseline && lost < 50, "双解关联引入跳变或增加丢失");
        if (z == 3)
            check(lost < 10 && alternate > 0, "时序消歧未恢复近距离观测");
    }
}

void check_solved_track(vision::Solver &solver, const std::string &path)
{
    vision::Tracker tracker(path);
    std::chrono::steady_clock::time_point t{};
    std::optional<vision::Target> target;
    for (int k = 0; k < 120; ++k)
    {
        solver.set_attitude(0.04 * std::sin(k * 0.02), 0.02 * std::cos(k * 0.03));
        std::vector<Armor> armors(2);
        for (int i = 0; i < 2; ++i)
        {
            const double yaw = (135 + 90 * i) * deg2rad;
            const double r = i ? 0.28 : 0.2;
            const Eigen::Vector3d xyz(r * std::sin(yaw), i ? 0.04 : -0.04, 3.2 + r * std::cos(yaw));
            armors[i].corners = solver.project(xyz, yaw);
            solver.solve(armors[i]);
            check(armors[i].solved, "双板投影解算失败");
        }
        if (k == 0)
            armors.resize(1); // 指定参考板
        t += std::chrono::milliseconds(5 + k % 4);
        target = tracker.track(armors, t);
        check(target && target->unseen_s == 0, "未接收 Solver 的有效观测");
    }
    check(target->state == vision::TrackState::Tracking &&
              std::abs(target->radii[1] - 0.28) < 0.01 && std::abs(target->dy - 0.08) < 0.01,
          "Solver 到 Tracker 的几何量不一致");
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
        std::fprintf(stderr,
                     "用法：geometry_test configs/auto_aim.yaml [configs/geometry_test.yaml]\n");
        return 1;
    }
    const std::string path = argv[1];
    const auto config = YAML::LoadFile(path);
    const double nominal_pitch_deg = config["armor_tilt_deg"].as<double>() - 90.0;
    vision::Solver solver(path);
    check_noise_estimate();
    check_transforms();
    check_poses(solver);
    check_full_pose(solver);
    check_noisy_pose(solver, nominal_pitch_deg, 0);
    check_noisy_pose(solver, nominal_pitch_deg + 15.0, 20); // 相对标称姿态多后仰 15°，自转 20°
    check_backtrack(solver);
    check_invalid(solver, config["solver_max_error_px"].as<double>());
    check_covariance(solver);
    check_solved_track(solver, path);
    check_noisy_track(solver, path, config["solver_corner_sigma_px"].as<double>());
    check_lightbars(argc == 3 ? argv[2] : "configs/geometry_test.yaml");
    check(tracker_response(path, 0) > tracker_response(path, 1), "未按观测协方差调整增益");
    return 0;
}
