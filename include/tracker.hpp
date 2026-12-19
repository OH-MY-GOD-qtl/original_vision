#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "armor.hpp"
#include "target.hpp"

namespace vision
{

// 每次 track 清零，拒绝原因按检测框计数，不按四个预测板计数。
struct TrackStats
{
    int invalid = 0;
    int wrong_unit = 0;
    int angle = 0;
    int distance = 0;
    int rejected_nis = 0;
    double nis_sum = 0.0;
    double max_nis = 0.0; // 成功更新中最大的先验 NIS
    int duplicate = 0;
    int rejected_update = 0;
    int accepted = 0;
    int alternatives = 0; // 成功更新中采用备选解的数量
};

class Tracker
{
  public:
    explicit Tracker(const std::string &config_path);

    // Lost 返回空，其余状态随目标传给下游，只有 Tracking 表示已确认且本帧有观测。
    std::optional<Target> track(const std::vector<Armor> &armors,
                                std::chrono::steady_clock::time_point t);

    const TrackStats &stats() const { return stats_; }

  private:
    TrackStats stats_;
    using Time = std::chrono::steady_clock::time_point;
    // [cx cy cz vx vy vz theta omega r0 r1 dy]
    enum
    {
        Theta = 6,
        Omega,
        R0,
        R1,
        Dy,
        N
    };
    using State = Eigen::Matrix<double, N, 1>;
    using Covariance = Eigen::Matrix<double, N, N>;

    // CV 只传播原 11 维。CA 另存 [ax, ay, az, α] 及其与原状态的交叉协方差。
    using Cross = Eigen::Matrix<double, N, 4>;
    struct Estimate
    {
        State x = State::Zero();
        Covariance P = Covariance::Identity();
        Eigen::Vector4d acceleration = Eigen::Vector4d::Zero();
        Cross cross = Cross::Zero();
        Eigen::Matrix4d variance = Eigen::Matrix4d::Zero();
    };

    struct Observation
    {
        Eigen::Vector4d residual;
        Eigen::Matrix<double, 4, N> H;
        Eigen::Matrix4d R;
        Eigen::Matrix4d S;
    };
    Observation observe(const Estimate &estimate, const ArmorPose &armor, int i) const;
    bool correct(Estimate &estimate, const ArmorPose &armor, int i, double &log_likelihood) const;
    void start_motion();
    void predict_cv(Estimate &estimate, double dt) const;
    void predict_ca(Estimate &estimate, double dt) const;
    static Estimate mix(const Estimate &cv, const Estimate &ca, double weight);
    bool initialize(const std::vector<Armor> &armors);
    void anchor(const Armor &first);
    void predict(double dt);
    bool associate(const std::vector<Armor> &armors);
    bool update(const ArmorPose &armor, int i);
    Eigen::Matrix4d noise(const ArmorPose &armor) const;
    Target current() const;

    Estimate estimate_, cv_, ca_;
    double ca_weight_ = 0.0;
    Time last_{};
    Time last_seen_{};
    TrackState state_ = TrackState::Lost;
    int hits_ = 0;
    bool establishing_ = false; // 首次建轨需要独立的单帧解支持，遮挡后的重确认沿用已有板号
    int unit_ = 0;

    enum class Model { CV, Adaptive, CA, IMM };
    double jerk_noise_;
    double angular_jerk_noise_;
    double cv_to_ca_;
    double ca_to_cv_;
    Model model_ = Model::CV;
    double noise_scale_ = 1.0;
    double adaptive_tau_;
    double adaptive_max_;
    double process_noise_;
    double lateral_noise_;
    double depth_noise_;
    double yaw_noise_;
    double rotation_noise_;
    double radius_;
    double radius_tolerance_;
    double geometry_sigma_;
    double max_dy_;
    double max_distance_;
    double max_depth_;
    double max_nis_;
    double max_angle_;
    double max_lost_s_;
    double reconfirm_s_;
    double reconfirm_nis_;
    double geometry_ready_sigma_;
    double rotation_ready_sigma_;
    int confirm_frames_;
};

} // namespace vision
