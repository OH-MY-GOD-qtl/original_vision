#include "aimer.hpp"
#include "angle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace
{

constexpr double vel_step_s = 0.005; // 前馈中心差分的半步长，预瞄模型是解析的，5ms 已足够准

// 二次阻力下飞完距离 d 的时间；k = 0 时退化成 d/v0，与不算阻力完全一致
double flight_time(double k, double d, double v0)
{
    return k > 0.0 ? std::expm1(k * d) / (k * v0) : d / v0;
}

// 朝 0 走一步，单步不超过 step
double toward_zero(double value, double step)
{
    if (value > step)
        return value - step;
    if (value < -step)
        return value + step;
    return 0.0;
}

} // namespace

namespace vision
{

Aimer::Aimer(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path); // 缺少配置项或类型错误会抛异常
    const auto axis = yaml["pitch_axis_offset_mm"].as<std::array<double, 3>>();
    pitch_axis_ = Eigen::Vector3d(axis[0], axis[1], axis[2]) / 1000.0;
    barrel_length_ = yaml["barrel_length_mm"].as<double>() / 1000.0;
    if (!pitch_axis_.allFinite() || !std::isfinite(barrel_length_) || barrel_length_ < 0)
        throw std::invalid_argument("pitch_axis_offset_mm 必须有限，barrel_length_mm 必须有限且非负");
    gravity_ = yaml["gravity"].as<double>();
    air_drag_k_ = yaml["air_drag_k"].as<double>();
    lost_hold_s_ = yaml["lost_hold_ms"].as<double>() / 1000.0;
    return_rad_per_s_ = yaml["return_deg_per_s"].as<double>() * deg2rad;
    latency_s_ = yaml["latency_ms"].as<double>() / 1000.0;
    fire_miss_m_ = yaml["fire_miss_mm"].as<double>() / 1000.0;
    fire_delay_s_ = yaml["fire_delay_ms"].as<double>() / 1000.0;
    fire_max_frame_gap_s_ = yaml["fire_max_frame_gap_ms"].as<double>() / 1000.0;
    if (!std::isfinite(fire_max_frame_gap_s_) || fire_max_frame_gap_s_ <= 0)
        throw std::invalid_argument("fire_max_frame_gap_ms 必须为有限正数");
    fire_min_dist_m_ = yaml["fire_min_dist_mm"].as<double>() / 1000.0;
    fire_max_dist_m_ = yaml["fire_max_dist_mm"].as<double>() / 1000.0;
}

Eigen::Vector3d Aimer::pitch_origin(double yaw) const
{
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()) * pitch_axis_;
}

Eigen::Vector3d Aimer::from_pitch(const Eigen::Vector3d &point) const
{
    // 在随 yaw 转动的坐标系中，枪管轴线上的点与 pitch 轴具有相同的 x。
    const double horizontal = std::hypot(point.x(), point.z());
    if (horizontal <= std::abs(pitch_axis_.x()))
        return Eigen::Vector3d::Zero();
    const double yaw = std::atan2(point.x(), point.z()) - std::asin(pitch_axis_.x() / horizontal);
    return point - pitch_origin(yaw);
}

double Aimer::muzzle_range(const Eigen::Vector3d &point) const
{
    return std::max(0.0, from_pitch(point).norm() - barrel_length_);
}

Eigen::Vector3d Aimer::aim_point(const Command &command) const
{
    return pitch_origin(command.yaw) +
           (barrel_length_ + command.distance) * direction_of(command.yaw, command.pitch);
}

bool Aimer::aimed_at(
    const Command &command, double gimbal_yaw, double gimbal_pitch, double &miss) const
{
    // 当前枪管轴线与过瞄准点、垂直于指令方向的平面相交；两姿态的 pitch 轴位置可不同。
    const Eigen::Vector3d dir_cmd = direction_of(command.yaw, command.pitch);
    const Eigen::Vector3d dir_gimbal = direction_of(gimbal_yaw, gimbal_pitch);
    const Eigen::Vector3d delta = aim_point(command) - pitch_origin(gimbal_yaw);
    const double cosine = dir_cmd.dot(dir_gimbal);
    const double along = cosine > 0.0 ? delta.dot(dir_cmd) / cosine : 0.0;
    miss = (delta - along * dir_gimbal).norm();
    return along > barrel_length_ && miss < fire_miss_m_ &&
           command.distance > fire_min_dist_m_ && command.distance < fire_max_dist_m_;
}

Command Aimer::aim(
    const std::optional<Target> &target, double bullet_speed, double gimbal_yaw,
    double gimbal_pitch, std::chrono::steady_clock::time_point t)
{
    // 首帧 last_call_ 还是 epoch，dt 取 0，否则归零步长会大到一步到位
    const double dt = started_ ? std::chrono::duration<double>(t - last_call_).count() : 0.0;
    if (started_ && t <= last_call_)
    {
        on_target_since_.reset();
        started_ = false;
        last_command_ = {};
        last_command_.control = false;
        last_command_.is_empty = true;
        return last_command_;
    }
    last_call_ = t;

    if (!started_) // 首帧把云台当前姿态当作原位，否则会直接下发 0,0 把云台拽走
    {
        last_command_.yaw = gimbal_yaw;
        last_command_.pitch = gimbal_pitch;
        last_target_ = t;
        started_ = true;
    }

    if (target)
    {
        last_target_ = t;
        last_command_ = solve(*target, bullet_speed);
        if (!last_command_.control)
        {
            on_target_since_.reset();
            return last_command_;
        }

        double miss_m = 0.0;
        const bool aligned = aimed_at(last_command_, gimbal_yaw, gimbal_pitch, miss_m);
        const bool aimed = target->state == TrackState::Tracking && aligned;
        if (!aimed)
            on_target_since_.reset(); // 待确认和纯预测只跟随，不计入连续对准时间
        else if (!on_target_since_ || dt > fire_max_frame_gap_s_)
            on_target_since_ = t; // 断帧后轨迹可能仍有效，连续对准从恢复帧重新计时
        const double aim_s = on_target_since_
                                 ? std::chrono::duration<double>(t - *on_target_since_).count()
                                 : 0.0;
        last_command_.shoot = aimed && aim_s >= fire_delay_s_;
        last_command_.miss = miss_m;
        last_command_.aim_s = aim_s;
        last_command_.is_empty = false;
        return last_command_;
    }

    last_command_.is_empty = true; // 目标丢了，但停留和归零仍由视觉接管
    last_command_.shoot = false;   // 丢目标立刻停火，别把上一帧的 mode 2 带下去
    on_target_since_.reset();
    last_command_.miss = 0.0;      // 停留期没有对准这回事，上屏也不该留旧值
    last_command_.aim_s = 0.0;
    last_command_.yaw_vel = 0.0;   // 没有目标就没有前馈，否则云台会按旧速度一直漂
    last_command_.pitch_vel = 0.0;
    last_command_.yaw_acc = 0.0;   // 二阶导同理，别把上一帧带下去
    last_command_.pitch_acc = 0.0;

    if (std::chrono::duration<double>(t - last_target_).count() < lost_hold_s_)
        return last_command_; // 停留期：保持原位

    const double step = return_rad_per_s_ * dt; // 每次调用只走这么多，所以是缓慢归零
    last_command_.yaw = toward_zero(last_command_.yaw, step);
    last_command_.pitch = toward_zero(last_command_.pitch, step);
    last_command_.distance = 0.0;
    last_command_.flight = 0.0;
    last_command_.armor_yaw = 0.0;
    last_command_.control = last_command_.yaw != 0.0 || last_command_.pitch != 0.0; // 两轴归零就交还
    return last_command_;
}

Command Aimer::solve(const Target &target, double bullet_speed) const
{
    // 先粗算飞行时间，按弹着时刻选正对相机的那块板
    const int visible = best_plate(target, 0.0); // 参考板可能已转到背面
    const double now_range = muzzle_range(target.armor(0.0, visible));
    const double coarse = flight_time(air_drag_k_, now_range, bullet_speed);
    const Eigen::Vector3d rough = target.armor(coarse + latency_s_, visible);
    const double rough_flight = flight_time(air_drag_k_, muzzle_range(rough), bullet_speed);
    const int plate = best_plate(target, rough_flight + latency_s_);

    double flight;
    const Eigen::Vector3d aim = ballistic_aim(target, bullet_speed, 0.0, plate, flight);

    Command command;
    command.distance = muzzle_range(aim);
    if (command.distance <= 0.0)
    {
        command.is_empty = true;
        command.control = false;
        return command;
    }
    const Eigen::Vector2d angles = angles_of(from_pitch(aim));
    command.yaw = angles.x();
    command.pitch = angles.y(); // 正为向上
    command.flight = flight;
    command.armor_yaw = target.armor_yaw(flight + latency_s_, plate); // 框的朝向按这块板画

    // 前馈：光轴角速度与角加速度，对预瞄模型做中心差分
    // 时间平移 s 重算预瞄和重力修正，否则距离变化时会漏掉下坠量的变化
    // 不用帧间差分：换板时光轴瞬跳 3.33°，6ms 帧间隔会算出 550°/s 的假尖峰
    const auto angles_at = [&](double s)
    {
        double shifted_flight;
        const auto shifted = ballistic_aim(target, bullet_speed, s, plate, shifted_flight);
        return muzzle_range(shifted) > 0.0 ? angles_of(from_pitch(shifted)) : angles;
    };
    const Eigen::Vector2d back = angles_at(-vel_step_s);
    const Eigen::Vector2d front = angles_at(vel_step_s);
    command.yaw_vel = (front.x() - back.x()) / (2 * vel_step_s);
    command.pitch_vel = (front.y() - back.y()) / (2 * vel_step_s);
    command.yaw_acc = (front.x() - 2 * angles.x() + back.x()) / (vel_step_s * vel_step_s);
    command.pitch_acc = (front.y() - 2 * angles.y() + back.y()) / (vel_step_s * vel_step_s);

    return command;
}

Eigen::Vector3d Aimer::ballistic_aim(
    const Target &target, double bullet_speed, double s, int plate, double &flight) const
{
    // 两段式初值：先按当前位置估飞行时间，再前推目标重算
    const double coarse =
        flight_time(air_drag_k_, muzzle_range(target.armor(s, plate)), bullet_speed);
    const Eigen::Vector3d rough = target.armor(s + coarse + latency_s_, plate);
    flight = flight_time(air_drag_k_, muzzle_range(rough), bullet_speed);

    // 重力抬高瞄准点后倾斜弹道变长，flight 用抬高后的距离重算到自洽
    const auto aim_at = [&](double f)
    {
        Eigen::Vector3d p = target.armor(s + f + latency_s_, plate);
        p.y() -= 0.5 * gravity_ * f * f; // 重力下坠，y 朝下所以减 y 等于抬高
        return p;
    };
    Eigen::Vector3d aim = aim_at(flight);
    for (int i = 0; i < 5; ++i)
    {
        flight = flight_time(air_drag_k_, muzzle_range(aim), bullet_speed);
        aim = aim_at(flight);
    }
    return aim;
}

int Aimer::best_plate(const Target &target, double t) const
{
    // 板面法线沿半径向外，与「板指向相机」最平行的那块最正对
    int best = 0;
    double best_face = -1.0;
    for (int i = 0; i < Target::armor_count; ++i)
    {
        const double face =
            direction_of(target.armor_yaw(t, i), 0.0).dot(-target.armor(t, i).normalized());
        if (face > best_face)
        {
            best_face = face;
            best = i;
        }
    }
    return best;
}

} // namespace vision
