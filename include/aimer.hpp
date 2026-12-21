#pragma once

#include <chrono>
#include <optional>
#include <string>

#include <Eigen/Core>

#include "command.hpp"
#include "target.hpp"

namespace vision
{

// 瞄准：目标 → 云台指令；无目标时先原位停留，再缓慢归零
class Aimer
{
  public:
    explicit Aimer(const std::string &config_path);

    Command aim(
        const std::optional<Target> &target, double bullet_speed, double gimbal_yaw,
        double gimbal_pitch, std::chrono::steady_clock::time_point t);

    // 指令对应的世界系瞄准点（已抬高补偿重力），供投影显示
    Eigen::Vector3d aim_point(const Command &command) const;

  private:
    Eigen::Vector3d pitch_origin(double yaw) const;
    Eigen::Vector3d from_pitch(const Eigen::Vector3d &point) const;
    double muzzle_range(const Eigen::Vector3d &point) const;
    bool aimed_at(
        const Command &command, double gimbal_yaw, double gimbal_pitch, double &miss) const;
    Eigen::Vector3d pitch_axis_;  // 小 yaw 零位时的 pitch 轴位置，m
    double barrel_length_;        // pitch 轴沿枪管到枪口，m

    Command solve(const Target &target, double bullet_speed) const;
    // 返回世界系重力修正后的预瞄点，flight 返回收敛后的飞行时间，s 为目标模型时间平移
    Eigen::Vector3d ballistic_aim(
        const Target &target, double bullet_speed, double s, int plate, double &flight) const;
    int best_plate(const Target &target, double t) const; // t 时刻最正面朝向相机的板

    double gravity_;          // 重力加速度，m/s²，方向竖直向下
    double air_drag_k_;       // 空气阻力系数，1/m，0 表示不算阻力
    double lost_hold_s_;      // 丢失目标后原位停留时长
    double return_rad_per_s_; // 归位角速度
    double latency_s_;        // 曝光中点到云台到位的延迟，s
    double fire_miss_m_;      // 弹着点横向偏差上限，m，超过就算没对准
    double fire_delay_s_;     // 连续对准多久才开火，s
    double fire_max_frame_gap_s_; // 连续对准允许的最大帧间隔，s
    double fire_min_dist_m_;  // 射程下限，m
    double fire_max_dist_m_;  // 射程上限，m
    bool started_ = false;    // 首帧已把当前云台姿态当作原位
    Command last_command_{};  // 最近一次发出的指令
    std::chrono::steady_clock::time_point last_target_{}; // 最后一次看到目标的时刻
    std::chrono::steady_clock::time_point last_call_{};   // 上一次调用时刻，用来算步长
    std::optional<std::chrono::steady_clock::time_point> on_target_since_; // 连续对准的起点
};

} // namespace vision
