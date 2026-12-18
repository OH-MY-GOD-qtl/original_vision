#include "tracker.hpp"

#include <cmath>

#include <Eigen/Cholesky>
#include <yaml-cpp/yaml.h>

namespace vision
{

Tracker::Tracker(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path); // 缺少配置项或类型错误会抛异常
    process_noise_ = yaml["track_process_noise"].as<double>();
    jerk_noise_ = yaml["track_jerk_noise"].as<double>();
    measure_noise_ = yaml["track_measure_noise"].as<double>();
    yaw_noise_ = yaml["track_yaw_noise"].as<double>();
    rotation_noise_ = yaml["track_rotation_noise"].as<double>();
    radius_ = yaml["armor_radius"].as<double>() / 1000.0; // 配置写 mm，算的时候用 m
    radius_tolerance_ = yaml["armor_radius_tolerance"].as<double>() / 1000.0;
    max_lost_s_ = yaml["track_max_lost_ms"].as<double>() / 1000.0;
}

Target Tracker::current() const
{
    Target target;
    target.center = x_.head<3>();
    target.velocity = x_.segment<3>(3);
    target.acceleration = Eigen::Vector3d(x_(6), 0.0, x_(7)); // 竖直方向没有加速度状态
    target.radius = radius_;
    target.theta = x_(8);
    target.omega = x_(9);
    return target;
}

std::optional<Target> Tracker::track(
    const std::vector<Armor> &armors, std::chrono::steady_clock::time_point t)
{
    if (!inited_)
    {
        const Armor *first = nullptr; // 第一帧没有历史，取第一块解算成功的板
        for (const auto &armor : armors)
        {
            if (!armor.solved)
                continue;
            first = &armor;
            break;
        }
        if (!first)
            return std::nullopt;

        x_.setZero();
        x_(8) = first->yaw;                                // 板面角度直接给出装甲板在圆上的方位
        x_.head<3>() = first->xyz - current().armor(0.0); // 圆心在板子身后一个半径
        P_.setZero();
        P_.diagonal() << 1, 1, 1, 100, 100, 100, 100, 100, 0.1, 25; // 速度、加速度、转速先不信
        last_ = t;
        last_seen_ = t;
        inited_ = true;

        return current(); // omega 保持 0，等第二帧才有转速
    }

    predict(std::chrono::duration<double>(t - last_).count());
    last_ = t;

    const Eigen::Vector3d predicted = current().armor(0.0); // 预测的那块板在哪
    const Armor *nearest = nullptr;
    double nearest_sq = 0;
    for (const auto &armor : armors)
    {
        if (!armor.solved)
            continue;
        const Eigen::Vector3d offset = armor.xyz - x_.head<3>();
        if (std::abs(std::hypot(offset.x(), offset.z()) - radius_) > radius_tolerance_)
            continue; // 不在这台机器人的圆上，多半是另一台
        const double sq = (armor.xyz - predicted).squaredNorm();
        if (!nearest || sq < nearest_sq)
        {
            nearest = &armor;
            nearest_sq = sq;
        }
    }

    if (!nearest)
    {
        if (std::chrono::duration<double>(t - last_seen_).count() > max_lost_s_)
        {
            inited_ = false; // 丢太久，下块板重新起步
            return std::nullopt;
        }
        return current(); // 短暂丢失就靠预测撑过去
    }

    last_seen_ = t;
    update(*nearest);
    return current();
}

void Tracker::predict(double dt)
{
    // 圆心 x/z 匀加速、y 等速，转角按角速度推进
    Covariance F = Covariance::Identity();
    F.block<3, 3>(0, 3) = dt * Eigen::Matrix3d::Identity();
    F(0, 6) = dt * dt / 2; // ax 进 cx
    F(2, 7) = dt * dt / 2; // az 进 cz
    F(3, 6) = dt;          // ax 进 vx
    F(5, 7) = dt;          // az 进 vz
    F(8, 9) = dt;          // ω 进 θ

    // x/z 用白噪声加加速度，y 用白噪声加速度，转角用白噪声角加速度
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;
    const double dt5 = dt4 * dt;
    Covariance Q = Covariance::Zero();
    Q(0, 0) = jerk_noise_ * dt5 / 20;
    Q(0, 3) = jerk_noise_ * dt4 / 8;
    Q(0, 6) = jerk_noise_ * dt3 / 6;
    Q(3, 0) = Q(0, 3);
    Q(3, 3) = jerk_noise_ * dt3 / 3;
    Q(3, 6) = jerk_noise_ * dt2 / 2;
    Q(6, 0) = Q(0, 6);
    Q(6, 3) = Q(3, 6);
    Q(6, 6) = jerk_noise_ * dt;
    Q(2, 2) = Q(0, 0); // z 轴与 x 轴同一块
    Q(2, 5) = Q(0, 3);
    Q(2, 7) = Q(0, 6);
    Q(5, 2) = Q(3, 0);
    Q(5, 5) = Q(3, 3);
    Q(5, 7) = Q(3, 6);
    Q(7, 2) = Q(6, 0);
    Q(7, 5) = Q(6, 3);
    Q(7, 7) = Q(6, 6);
    Q(1, 1) = process_noise_ * dt3 / 3;
    Q(1, 4) = process_noise_ * dt2 / 2;
    Q(4, 1) = Q(1, 4);
    Q(4, 4) = process_noise_ * dt;
    Q(8, 8) = rotation_noise_ * dt3 / 3;
    Q(8, 9) = rotation_noise_ * dt2 / 2;
    Q(9, 8) = Q(8, 9);
    Q(9, 9) = rotation_noise_ * dt;

    x_ = F * x_;
    P_ = F * P_ * F.transpose() + Q;
}

void Tracker::update(const Armor &armor)
{
    // 板面角度是 atan2 出来的，落在 ±π；状态里的转角一直在累加，先折到同一分支
    double diff = std::remainder(armor.yaw - x_(8), 2 * pi);
    if (std::abs(diff) > plate_spacing() / 2)
    {
        x_(8) += diff; // 换板：转角直接对齐新板，转速不受影响
        diff = 0.0;    // 这一帧已经对齐，不再用它修正转角
    }
    const double yaw = x_(8) + diff;

    const double theta = x_(8);
    const double s = std::sin(theta);
    const double c = std::cos(theta);

    // 观测是装甲板位置和板面角度，位置对转角有耦合
    Eigen::Matrix<double, 4, 10> H = Eigen::Matrix<double, 4, 10>::Zero();
    H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
    H(0, 8) = radius_ * c;
    H(2, 8) = -radius_ * s;
    H(3, 8) = 1.0;

    // 几何测量协方差已经在世界系，另加模型与安装误差的方差下限
    Eigen::Matrix4d R = armor.covariance;
    R.diagonal().head<3>().array() += measure_noise_;
    R(3, 3) += yaw_noise_;

    Eigen::Vector4d z;
    z << armor.xyz, yaw;

    Eigen::Vector4d h;
    h << current().armor(0.0), x_(8);

    const Eigen::Matrix4d S = H * P_ * H.transpose() + R;
    const Eigen::Matrix<double, 10, 4> K = S.ldlt().solve(H * P_).transpose();

    x_ += K * (z - h);
    const Covariance A = Covariance::Identity() - K * H;
    P_ = A * P_ * A.transpose() + K * R * K.transpose(); // Joseph 形式，保留对称性
}

} // namespace vision
