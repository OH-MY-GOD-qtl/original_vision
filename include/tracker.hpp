#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "armor.hpp"
#include "estimation/adaptive.hpp"
#include "estimation/imm.hpp"
#include "motion/prediction.hpp"
#include "target.hpp"

namespace YAML
{
class Node;
}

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
    explicit Tracker(const YAML::Node &yaml);

    // Lost 返回空，其余状态随目标传给下游，只有 Tracking 表示已确认且本帧有观测。
    std::optional<Target> track(const std::vector<Armor> &armors,
                                std::chrono::steady_clock::time_point t);

    const TrackStats &stats() const { return stats_; }

  private:
    TrackStats stats_;
    using Time = std::chrono::steady_clock::time_point;
    using Estimate = motion::Estimate;

    enum class Model { CV, Adaptive, CA, IMM };
    enum class Rotation { Follow, CV, CA };

    struct Observation
    {
        Eigen::Vector4d residual;
        Eigen::Matrix<double, 4, motion::StateSize> H;
        Eigen::Matrix4d R;
        Eigen::Matrix4d S;
    };
    Observation observe(const Estimate &estimate, const ArmorPose &armor, int i) const;
    bool correct(Estimate &estimate, const ArmorPose &armor, int i, double &log_likelihood) const;
    bool angular_ca(Model branch) const;
    bool has_acceleration() const;
    double ca_weight() const;
    void start_motion();
    bool initialize(const std::vector<Armor> &armors);
    void anchor(const Armor &first);
    void predict(double dt);
    bool associate(const std::vector<Armor> &armors);
    bool update(const ArmorPose &armor, int i);
    Eigen::Matrix4d noise(const ArmorPose &armor) const;
    Target current() const;

    Estimate estimate_;
    estimation::Imm imm_;
    estimation::AdaptiveNoise adaptive_;
    Time last_{};
    Time last_seen_{};
    TrackState state_ = TrackState::Lost;
    int hits_ = 0;
    bool establishing_ = false; // 首次建轨需要独立的单帧解支持，遮挡后的重确认沿用已有板号
    int unit_ = 0;

    Rotation rotation_ = Rotation::Follow;
    double jerk_noise_;
    double angular_jerk_noise_;
    Model model_ = Model::CV;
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
