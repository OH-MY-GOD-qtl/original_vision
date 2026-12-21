#include "aimer.hpp"
#include "viz.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace
{
using namespace vision;

void check(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

void save(const YAML::Node &config, const std::string &path)
{
    std::ofstream out(path);
    out << config;
    check(out.good(), "无法写入测试配置");
}

void verify(const YAML::Node &config, const YAML::Node &scene, const std::string &path)
{
    save(config, path);
    Aimer aimer(path);
    const auto axis = config["pitch_axis_offset_mm"].as<std::array<double, 3>>();
    const auto offset = config["barrel_offset_mm"].as<std::array<double, 2>>();
    const auto angles = config["barrel_angles_deg"].as<std::array<double, 2>>();
    const double length = config["barrel_length_mm"].as<double>() / 1000.0;
    const double yaw = scene["yaw_deg"].as<double>() * deg2rad;
    const double pitch = scene["pitch_deg"].as<double>() * deg2rad;
    const double d = scene["distance_m"].as<double>();

    // 独立组合齐次变换，避免用被测的 ray() 构造反解真值。
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()));
    pose.translate(Eigen::Vector3d(axis.data()) / 1000.0);
    pose.rotate(Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()));
    pose.translate(Eigen::Vector3d(offset[0], offset[1], 0) / 1000.0);
    pose.rotate(Eigen::AngleAxisd(angles[0] * deg2rad, Eigen::Vector3d::UnitY()));
    pose.rotate(Eigen::AngleAxisd(angles[1] * deg2rad, Eigen::Vector3d::UnitX()));
    const Eigen::Vector3d point = pose * Eigen::Vector3d(0, 0, length + d);
    Command reference;
    reference.yaw = yaw;
    reference.pitch = pitch;
    reference.distance = d;
    check((aimer.aim_point(reference) - point).norm() < 1e-9, "枪口正变换错误");
    const Eigen::Vector3d behind = pose * Eigen::Vector3d(0, 0, length * 0.9);

    // 根据已知弹着点倒推出曝光时的目标位置，使用生产配置的速度、阻力和延迟。
    const double speed = config["bullet_speed"].as<double>();
    const double k = config["air_drag_k"].as<double>();
    const double flight = k > 0 ? std::expm1(k * d) / (k * speed) : d / speed;
    const auto v = scene["velocity_m_s"].as<std::array<double, 3>>();
    Target target;
    target.state = TrackState::Tracking;
    target.velocity = Eigen::Vector3d(v.data());
    target.center = point - (flight + config["latency_ms"].as<double>() / 1000) * target.velocity;
    target.center.y() += 0.5 * config["gravity"].as<double>() * flight * flight;
    const auto cmd = aimer.aim(target, speed, yaw, pitch, {});
    check(cmd.control && std::abs(cmd.yaw - yaw) < 1e-7 && std::abs(cmd.pitch - pitch) < 1e-7 &&
              std::abs(cmd.flight - flight) < 1e-7 && std::abs(cmd.distance - d) < 1e-6 &&
              cmd.miss < 1e-6 && (aimer.aim_point(cmd) - point).norm() < 1e-6,
          "预瞄、对准或投影未使用枪管外参");
    check(has_aim_marker(cmd), "有效解没有预测标记");
    auto display = cmd;
    display.is_empty = true;
    check(!has_aim_marker(display), "停留期仍显示上帧预测标记");
    display.distance = 0;
    check(!has_aim_marker(display), "归零期仍显示预测标记");
    display.is_empty = false;
    check(!has_aim_marker(display), "零距离仍显示预测标记");
    display.distance = std::numeric_limits<double>::infinity();
    check(!has_aim_marker(display), "非有限距离仍显示预测标记");
    target.center = behind;
    target.velocity.setZero();
    const auto next = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(1);
    const auto invalid = aimer.aim(target, speed, yaw, pitch, next);
    check(!has_aim_marker(invalid), "无效解仍显示预测标记");
    check(!invalid.control && !invalid.shoot && invalid.is_empty, "无效解仍在控制");
}
} // namespace

int main(int, char **argv)
{
    auto config = YAML::LoadFile(argv[1]);
    const auto scene = YAML::LoadFile(argv[2])["barrel"];
    config["pitch_axis_offset_mm"] = scene["pitch_axis_offset_mm"];
    config["barrel_length_mm"] = scene["barrel_length_mm"];
    for (bool tilted : {false, true})
        for (bool shifted : {false, true})
        {
            config["barrel_angles_deg"] = tilted ? scene["barrel_angles_deg"] : YAML::Load("[0,0]");
            config["barrel_offset_mm"] = shifted ? scene["barrel_offset_mm"] : YAML::Load("[0,0]");
            verify(config, scene, argv[3]);
        }
    config["barrel_angles_deg"] = YAML::Load("[1]");
    save(config, argv[3]);
    try
    {
        vision::Aimer invalid(argv[3]);
    }
    catch (const YAML::Exception &)
    {
        return 0;
    }
    throw std::runtime_error("接受了错误维度的安装角");
}
