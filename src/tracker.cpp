#include "tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <yaml-cpp/yaml.h>

namespace vision
{

Tracker::Tracker(const std::string &config_path) : Tracker(YAML::LoadFile(config_path)) {}

Tracker::Tracker(const YAML::Node &yaml)
    : imm_(yaml["track_cv_to_ca"].as<double>(), yaml["track_ca_to_cv"].as<double>()),
      adaptive_(yaml["track_adaptive_tau_ms"].as<double>() / 1000.0,
                yaml["track_adaptive_max_scale"].as<double>())
{
    const auto positive = [&](const char *key)
    {
        const double value = yaml[key].as<double>();
        if (!(value > 0 && std::isfinite(value)))
            throw std::invalid_argument(std::string(key) + " 必须为有限正数");
        return value;
    };
    const auto model = yaml["track_motion_model"].as<std::string>();
    if (model == "adaptive")
        model_ = Model::Adaptive;
    else if (model == "ca")
        model_ = Model::CA;
    else if (model == "imm")
        model_ = Model::IMM;
    else if (model != "cv")
        throw std::invalid_argument("未知运动模型 " + model);
    if (const auto rotation = yaml["track_rotation_model"])
    {
        const auto name = rotation.as<std::string>();
        if (name == "cv")
            rotation_ = Rotation::CV;
        else if (name == "ca")
            rotation_ = Rotation::CA;
        else if (name != "follow")
            throw std::invalid_argument("未知自转模型 " + name);
    }
    jerk_noise_ = positive("track_jerk_noise");
    angular_jerk_noise_ = positive("track_angular_jerk_noise");
    process_noise_ = positive("track_process_noise");
    lateral_noise_ = positive("track_lateral_noise");
    depth_noise_ = positive("track_depth_noise");
    yaw_noise_ = positive("track_yaw_noise");
    rotation_noise_ = positive("track_rotation_noise");
    radius_ = positive("armor_radius") / 1000.0;
    radius_tolerance_ = positive("armor_radius_tolerance") / 1000.0;
    geometry_sigma_ = positive("track_geometry_sigma_mm") / 1000.0;
    max_dy_ = positive("track_max_dy_mm") / 1000.0;
    max_distance_ = positive("track_max_distance_mm") / 1000.0;
    max_depth_ = positive("track_max_depth_mm") / 1000.0;
    max_nis_ = positive("track_max_nis");
    if (max_depth_ < max_distance_)
        throw std::invalid_argument("深度门限上限不能小于基础距离门限");
    max_angle_ = positive("track_max_angle_deg") * deg2rad;
    max_lost_s_ = positive("track_max_lost_ms") / 1000.0;
    reconfirm_s_ = positive("track_reconfirm_ms") / 1000.0;
    reconfirm_nis_ = positive("track_reconfirm_nis");
    geometry_ready_sigma_ = positive("track_geometry_ready_mm") / 1000.0;
    rotation_ready_sigma_ = positive("track_rotation_ready_rad_s");
    if (reconfirm_s_ > max_lost_s_ || reconfirm_nis_ > max_nis_)
        throw std::invalid_argument("重确认门限不得大于超时和关联门限");
    confirm_frames_ = yaml["track_confirm_frames"].as<int>();
    if (radius_tolerance_ >= radius_ || max_angle_ >= plate_spacing() / 2 || confirm_frames_ < 2)
        throw std::invalid_argument("半径容差须小于半径，角度门限须小于半个板间角，确认至少两帧");
}

Target Tracker::current() const
{
    const auto &x = estimate_.x;
    const auto &P = estimate_.P;
    Target target;
    target.acceleration = estimate_.acceleration.head<3>();
    target.alpha = estimate_.acceleration(3);
    target.quality.ca_weight = ca_weight();
    target.center = x.head<3>();
    target.velocity = x.segment<3>(3);
    target.theta = x(motion::Theta);
    target.omega = x(motion::Omega);
    target.radii = {x(motion::R0), x(motion::R1)};
    target.dy = x(motion::Dy);
    target.state = state_;
    target.unseen_s = std::chrono::duration<double>(last_ - last_seen_).count();
    auto &quality = target.quality;
    quality.radius_sigma = {std::sqrt(P(motion::R0, motion::R0)), std::sqrt(P(motion::R1, motion::R1))};
    quality.dy_sigma = std::sqrt(P(motion::Dy, motion::Dy));
    quality.omega_sigma = std::sqrt(P(motion::Omega, motion::Omega));
    quality.geometry_ready = quality.radius_sigma[0] < geometry_ready_sigma_ &&
                             quality.radius_sigma[1] < geometry_ready_sigma_ &&
                             quality.dy_sigma < geometry_ready_sigma_;
    quality.rotation_ready = quality.omega_sigma < rotation_ready_sigma_;
    quality.observed = stats_.accepted > 0;
    quality.noise_scale = adaptive_.scale;
    quality.nis = stats_.max_nis;
    return target;
}

std::optional<Target> Tracker::track(const std::vector<Armor> &armors, Time t)
{
    stats_ = {};
    if (state_ != TrackState::Lost)
    {
        if (t <= last_) // 重复或倒序帧不计入确认，也不做负时间预测
        {
            state_ = TrackState::Lost;
            return std::nullopt;
        }
        if (std::chrono::duration<double>(t - last_seen_).count() > max_lost_s_)
            state_ = TrackState::Lost; // 相机断帧后即使有观测也先重新建轨
    }

    if (state_ == TrackState::Lost)
    {
        if (!initialize(armors))
            return std::nullopt;
        last_ = last_seen_ = t;
        establishing_ = true;
        hits_ = 1;
        state_ = TrackState::Detecting;
        return current();
    }

    const double dt = std::chrono::duration<double>(t - last_).count();
    predict(dt);
    last_ = t;
    const bool matched = associate(armors);
    if (model_ == Model::Adaptive)
        adaptive_.update(dt, stats_.nis_sum, stats_.accepted);
    if (matched)
    {
        const double unseen = std::chrono::duration<double>(t - last_seen_).count();
        if (unseen > reconfirm_s_ ||
            (state_ == TrackState::TempLost && stats_.max_nis > reconfirm_nis_))
        {
            // 保留滤波状态和固定板号，只重置命中计数。当前有效观测计作第一帧。
            hits_ = 0;
            state_ = TrackState::Detecting;
        }
        last_seen_ = t;
        if (hits_ < confirm_frames_)
            ++hits_;
        if (hits_ >= confirm_frames_)
        {
            establishing_ = false;
            state_ = TrackState::Tracking;
        }
    }
    else if (state_ == TrackState::Detecting)
    {
        state_ = TrackState::Lost; // 未确认的单帧检测不续跟
        return std::nullopt;
    }
    else
        state_ = TrackState::TempLost;
    return current();
}

Eigen::Matrix4d Tracker::noise(const ArmorPose &armor) const
{
    Eigen::Matrix4d R = armor.covariance;
    const Eigen::Vector3d ray = armor.ray();
    R.diagonal().head<3>().array() += lateral_noise_;
    R.topLeftCorner<3, 3>() += (depth_noise_ - lateral_noise_) * ray * ray.transpose();
    R(3, 3) += yaw_noise_;
    return R;
}

static bool usable(const ArmorPose &a)
{
    if (!a.xyz.allFinite() || !a.camera_origin.allFinite() ||
        (a.xyz - a.camera_origin).squaredNorm() <= 0 || !std::isfinite(a.yaw) ||
        !a.covariance.allFinite() || !a.covariance.isApprox(a.covariance.transpose()))
        return false;
    const auto factor = a.covariance.ldlt();
    return factor.info() == Eigen::Success && factor.isPositive();
}

bool Tracker::initialize(const std::vector<Armor> &armors)
{
    const Armor *first = nullptr;
    for (const auto &a : armors)
        if (!a.solved || !a.alive || !usable(a))
            ++stats_.invalid;
        else if (!first || a.xyz.squaredNorm() < first->xyz.squaredNorm())
            first = &a;
    if (!first)
        return false;

    anchor(*first);
    return true;
}

void Tracker::anchor(const Armor &first)
{
    stats_.accepted = 1;
    unit_ = first.unit;
    estimate_ = {};
    auto &x = estimate_.x;
    auto &P = estimate_.P;
    x(motion::Theta) = first.yaw;
    x(motion::R0) = x(motion::R1) = radius_;
    const double s = std::sin(first.yaw), c = std::cos(first.yaw);
    x.head<3>() = first.xyz - radius_ * Eigen::Vector3d(s, 0, c);

    // 先给 [板心, v, yaw, ω, r0, r1, dy] 赋协方差，再把板心变换到圆心。
    // 保留圆心与半径、高差的相关性，单块静止板不能独立确定这些几何量。
    P.setZero();
    const Eigen::Matrix4d R = noise(first);
    P.topLeftCorner<3, 3>() = R.topLeftCorner<3, 3>();
    P.block<3, 1>(0, motion::Theta) = R.topRightCorner<3, 1>();
    P.block<1, 3>(motion::Theta, 0) = R.bottomLeftCorner<1, 3>();
    P(motion::Theta, motion::Theta) = R(3, 3);
    P.diagonal().segment<3>(3).setConstant(100);
    P(motion::Omega, motion::Omega) = 25;
    P.diagonal().segment<3>(motion::R0).setConstant(geometry_sigma_ * geometry_sigma_);
    motion::Covariance J = motion::Covariance::Identity();
    J(0, motion::Theta) = -radius_ * c;
    J(2, motion::Theta) = radius_ * s;
    J(0, motion::R0) = -s;
    J(2, motion::R0) = -c;
    J(1, motion::Dy) = -Target::height_factor(0);
    P = J * P * J.transpose();
    start_motion();
}

bool Tracker::associate(const std::vector<Armor> &armors)
{
    const Target predicted = current();
    struct Match
    {
        const ArmorPose *pose = nullptr;
        int index = 0;
        const Armor *source = nullptr;
        double score = 0.0;
        double nis = 0.0;
    };
    std::array<Match, Target::armor_count> matches{};
    for (const auto &a : armors)
    {
        if (!a.solved || !a.alive || !usable(a))
        {
            ++stats_.invalid;
            continue;
        }
        if (a.unit != unit_)
        {
            ++stats_.wrong_unit;
            continue;
        }
        Match best;
        bool aligned = false, nearby = false;
        const auto consider = [&](const ArmorPose &pose)
        {
            for (int i = 0; i < Target::armor_count; ++i)
            {
                // 板间角的一半大于角度门限，每个候选最多匹配一个编号。
                const double angle = std::remainder(pose.yaw - predicted.armor_yaw(0, i), 2 * pi);
                if (std::abs(angle) > max_angle_)
                    continue;
                aligned = true;
                // 只沿视线放宽单目深度误差。横向上限独立，避免邻车借大深度方差入门。
                const Eigen::Vector3d ray = pose.ray();
                const Eigen::Vector3d delta = pose.xyz - predicted.armor(0, i);
                const double depth = delta.dot(ray);
                const double variance = ray.dot(pose.covariance.topLeftCorner<3, 3>() * ray);
                const double base = max_distance_ * max_distance_;
                const double limit = std::min(max_depth_ * max_depth_, base + max_nis_ * variance);
                if ((delta - depth * ray).squaredNorm() / base + depth * depth / limit > 1)
                    return;
                nearby = true;
                const auto obs = observe(estimate_, pose, i);
                const auto factor = obs.S.ldlt();
                if (factor.info() != Eigen::Success || (factor.vectorD().array() <= 0).any())
                    return;
                const double nis = obs.residual.dot(factor.solve(obs.residual));
                // 高方差会压低 NIS，竞争同一编号时还要计入高斯似然的体积项。
                const double score = nis + factor.vectorD().array().log().sum();
                if (!std::isfinite(score) || nis > max_nis_)
                    return;
                if (!best.pose || score < best.score)
                    best = {&pose, i, &a, score, nis};
                return;
            }
        };
        consider(a);
        if (a.has_alternative && usable(a.alternative))
            consider(a.alternative);
        if (!best.pose)
        {
            if (nearby)
                ++stats_.rejected_nis;
            else if (aligned)
                ++stats_.distance;
            else
                ++stats_.angle;
            continue;
        }

        // 先在同一检测内消歧，再处理同一编号的重复框。一次检测最多更新一次。
        auto &slot = matches[best.index];
        if (slot.pose)
            ++stats_.duplicate;
        if (!slot.pose || best.score < slot.score)
            slot = best;
    }

    // 首帧若选错镜像，单靠预测会一直选到同一错误分支。只在首次建轨时，
    // 若所有匹配都依赖与单帧首选明显不同的备选解，改用本帧最优匹配的首选解起算。
    if (establishing_)
    {
        const Match *conflict = nullptr;
        for (const auto &match : matches)
        {
            if (!match.pose)
                continue;
            const double gap = std::remainder(match.pose->yaw - match.source->yaw, 2 * pi);
            if (std::abs(gap) <= max_angle_ / 2)
            {
                conflict = nullptr;
                break;
            }
            if (!conflict || match.score < conflict->score)
                conflict = &match;
        }
        if (conflict)
        {
            anchor(*conflict->source);
            hits_ = 0;
            return true;
        }
    }

    // 同一先验做关联，按固定编号逐板重新线性化。重复框不重复更新。
    for (int i = 0; i < Target::armor_count; ++i)
    {
        const auto &match = matches[i];
        if (!match.pose)
            continue;
        if (update(*match.pose, i))
        {
            ++stats_.accepted;
            stats_.alternatives += match.pose != match.source;
            stats_.nis_sum += match.nis;
            stats_.max_nis = std::max(stats_.max_nis, match.nis);
        }
        else
            ++stats_.rejected_update;
    }
    return stats_.accepted > 0;
}

Tracker::Observation Tracker::observe(const Estimate &estimate, const ArmorPose &armor, int i) const
{
    const auto &x = estimate.x;
    const auto &P = estimate.P;
    const double angle = x(motion::Theta) + i * plate_spacing();
    const double s = std::sin(angle), c = std::cos(angle);
    const int radius = motion::R0 + Target::group(i);
    Eigen::Vector4d residual;
    residual.head<3>() = armor.xyz - x.head<3>() -
        Eigen::Vector3d(x(radius) * s, Target::height_factor(i) * x(motion::Dy), x(radius) * c);
    residual(3) = std::remainder(armor.yaw - angle, 2 * pi);

    Eigen::Matrix<double, 4, motion::StateSize> H;
    H.setZero();
    H.block<3, 3>(0, 0).setIdentity();
    H(0, motion::Theta) = x(radius) * c;
    H(2, motion::Theta) = -x(radius) * s;
    H(3, motion::Theta) = 1.0;
    H(0, radius) = s;
    H(2, radius) = c;
    H(1, motion::Dy) = Target::height_factor(i);

    const Eigen::Matrix4d R = noise(armor);
    const Eigen::Matrix4d S = H * P * H.transpose() + R;
    return {residual, H, R, S};
}

bool Tracker::correct(Estimate &estimate, const ArmorPose &armor, int i, double &log_likelihood) const
{
    auto &x = estimate.x;
    auto &P = estimate.P;
    const auto [residual, H, R, S] = observe(estimate, armor, i);
    const auto factor = S.ldlt();
    if (factor.info() != Eigen::Success || (factor.vectorD().array() <= 0).any())
        return false;
    log_likelihood = -0.5 * (residual.dot(factor.solve(residual)) +
                             factor.vectorD().array().log().sum());
    if (!std::isfinite(log_likelihood))
        return false;
    const motion::Cross K = factor.solve(H * P).transpose();
    const motion::State next = x + K * residual;
    if (!next.allFinite() || std::abs(next(motion::R0) - radius_) > radius_tolerance_ ||
        std::abs(next(motion::R1) - radius_) > radius_tolerance_ ||
        std::abs(next(motion::Dy)) > max_dy_)
        return false;

    const motion::Covariance A = motion::Covariance::Identity() - K * H;
    const motion::Covariance posterior = A * P * A.transpose() + K * R * K.transpose();
    if (!posterior.allFinite())
        return false;
    if (has_acceleration())
    {
        // 观测不直接依赖加速度，额外四行增益来自交叉协方差。
        const Eigen::Matrix4d gain = factor.solve(H * estimate.cross).transpose();
        const Eigen::Vector4d acceleration = estimate.acceleration + gain * residual;
        const Eigen::Matrix4d variance = estimate.variance - gain * S * gain.transpose();
        const motion::Cross cross = A * estimate.cross;
        if (!acceleration.allFinite() || !variance.allFinite() || !cross.allFinite() ||
            (variance.diagonal().array() < 0).any())
            return false;
        estimate.acceleration = acceleration;
        estimate.variance = (variance + variance.transpose()) * 0.5;
        estimate.cross = cross;
    }
    x = next;
    P = (posterior + posterior.transpose()) * 0.5;
    return true;
}

} // namespace vision
