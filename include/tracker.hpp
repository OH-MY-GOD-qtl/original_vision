#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "armor.hpp"
#include "estimation/motion_filter.hpp"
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

    // t 为图像曝光中点，同帧多块板只预测一次
    // Lost 返回空，其余状态随目标传给下游，只有 Tracking 表示已确认且本帧有观测。
    std::optional<Target> track(const std::vector<Armor> &armors,
                                std::chrono::steady_clock::time_point t);

    const TrackStats &stats() const { return stats_; }

  private:
    TrackStats stats_;
    using Time = std::chrono::steady_clock::time_point;
    using Estimate = motion::Estimate;

    struct Observation
    {
        Eigen::Vector4d residual;                      // 实测减预测，板心 xyz（m）和最短 yaw 差（rad）
        Eigen::Matrix<double, 4, motion::StateSize> H; // 预测观测对状态的雅可比
        Eigen::Matrix4d R;                             // 测量协方差
        Eigen::Matrix4d S;                             // 残差协方差 H P Hᵀ + R
    };

    // 按第 i 块板计算观测残差。关联用融合状态，校正用各分支状态
    Observation observe(const Estimate &estimate, const ArmorPose &armor, int i) const;

    // 校正一个分支，log_likelihood 返回校正前的观测对数似然。失败时保留原估计
    bool correct(Estimate &estimate, const ArmorPose &armor, int i, double &log_likelihood) const;

    bool initialize(const std::vector<Armor> &armors); // 选离局部原点最近的有效板建轨
    void anchor(const Armor &first); // 以 first 为 0 号板反推圆心，重置滤波器

    // 用同一先验匹配板号并去重，再逐板校正。本帧接纳过观测则返回 true
    bool associate(const std::vector<Armor> &armors);

    Eigen::Matrix4d noise(const ArmorPose &armor) const; // 解算协方差叠加横向、深度和角度噪声
    Target current() const; // 本帧时刻的融合状态和跟踪质量

    estimation::MotionFilter filter_;
    Time last_{};      // 最近一次预测或建轨时刻，用于计算帧间隔
    Time last_seen_{}; // 最近一次接纳观测的时刻，用于判断丢失时长
    TrackState state_ = TrackState::Lost;
    int hits_ = 0;
    bool establishing_ = false; // 首次建轨需要独立的单帧解支持，遮挡后的重确认沿用已有板号
    int unit_ = 0;

    double lateral_noise_;        // 垂直视线方向的每轴附加方差，m²
    double depth_noise_;          // 沿视线方向的附加方差，m²
    double yaw_noise_;            // 板面 yaw 附加方差，rad²
    double radius_;               // 两组板的初始半径，m
    double radius_tolerance_;     // 半径相对初值的最大偏差，m
    double geometry_sigma_;       // 半径和高差的初始标准差，m
    double max_dy_;               // 两组板的高差绝对值上限，m
    double max_distance_;         // 关联椭球的横向半轴，m
    double max_depth_;            // 沿视线放宽后的半轴上限，m
    double max_nis_;              // 四维归一化创新平方（NIS）上限
    double max_angle_;            // 板面 yaw 残差上限，rad
    double max_lost_s_;           // 无有效观测超过此时长则丢弃轨迹，s
    double reconfirm_s_;          // 观测中断超过此时长则重新确认，s
    double reconfirm_nis_;        // 短暂丢失后触发重新确认的 NIS 门限
    double geometry_ready_sigma_; // 半径和高差可信时的标准差上限，m
    double rotation_ready_sigma_; // 角速度可信时的标准差上限，rad/s
    int confirm_frames_;          // 确认目标所需的连续命中帧数
};

} // namespace vision
