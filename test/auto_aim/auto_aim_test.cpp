// 真机全链路可视化：绿框检测 / 深绿框滤波后位置 / 红框红点击打位置
// 同时把数据推到 PlotJuggler（UDP JSON），默认收发，--offline 跳过串口，按 q 退出
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "aimer.hpp"
#include "angle.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "../gimbal/serial_args.hpp"
#include "plotter.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "viz.hpp"

namespace
{

using vision::rad2deg;             // 串口上下行都是弧度，只有上屏才转度
constexpr double lead_scale = 1.0; // 调试用：把击打点相对当前装甲板的位移放大，1 为真实值

} // namespace

int main(int argc, char *argv[])
{
    const auto serial_mode = bench::parse_mode(argc, argv);
    if (!serial_mode)
        return 1;
    const std::string config_path = argv[1];

    vision::Camera camera(config_path);
    vision::Detector detector(config_path);
    vision::Solver solver(config_path);
    vision::Tracker tracker(config_path);
    vision::Aimer aimer(config_path);
    vision::Gimbal gimbal(config_path, *serial_mode);

    vision::Plotter plotter;

    cv::namedWindow("auto_aim_test", cv::WINDOW_NORMAL);

    vision::Frame frame;
    camera.read(frame); // 首帧只用来定帧率基准
    auto last = frame.timestamp;

    while (true)
    {
        camera.read(frame);
        const double dt = std::chrono::duration<double>(frame.timestamp - last).count();
        last = frame.timestamp;

        gimbal.read();
        const auto attitude = gimbal.attitude_at(frame.timestamp);
        solver.set_attitude(attitude.yaw, attitude.pitch);

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors)
            solver.solve(armor);

        const vision::Armor *measured = nullptr; // 本次的观测，取第一块解算成功的
        for (const auto &armor : armors)
        {
            if (!armor.solved)
                continue;
            measured = &armor;
            break;
        }

        // 本帧观测的方向，与 tx/* 的指令角对比就能看出预瞄和延迟补偿做了多少
        const Eigen::Vector2d angles =
            measured ? vision::angles_of(measured->xyz) : Eigen::Vector2d::Zero();
        const double target_yaw = angles.x() * rad2deg;
        const double target_pitch = angles.y() * rad2deg;

        const auto tracked = tracker.track(armors, frame.timestamp);
        auto command = aimer.aim(tracked, gimbal.bullet_speed(), gimbal.yaw(),
                                 gimbal.pitch(), frame.timestamp);

        if (attitude.sample_gap_s < 0)
            command.shoot = false; // 零姿态不能证明实际对准
        gimbal.send(command); // 先发再画：后面的上屏和图元耗时不进下发延迟

        const double gimbal_yaw = gimbal.yaw() * rad2deg;
        const double gimbal_pitch = gimbal.pitch() * rad2deg;
        const double gimbal_yaw_vel = gimbal.yaw_vel() * rad2deg;
        const double gimbal_pitch_vel = gimbal.pitch_vel() * rad2deg;
        const double cmd_yaw = command.yaw * rad2deg;
        const double cmd_pitch = command.pitch * rad2deg;
        const double cmd_yaw_vel = command.yaw_vel * rad2deg;
        const double cmd_yaw_acc = command.yaw_acc * rad2deg;
        const double cmd_pitch_vel = command.pitch_vel * rad2deg;
        const double cmd_pitch_acc = command.pitch_acc * rad2deg;
        const int mode = vision::Gimbal::mode_of(command);
        const char *state = tracked ? vision::track_label(tracked->state)
                                    : (command.control ? "hold" : "return");
        const double time_s =
            std::chrono::duration<double>(frame.timestamp.time_since_epoch()).count();

        const auto &stats = tracker.stats();
        const bool dual = measured && measured->has_alternative;
        double depth_sigma = 0.0;
        if (measured)
        {
            const Eigen::Vector3d ray = measured->ray();
            depth_sigma = std::sqrt(ray.dot(measured->covariance.topLeftCorner<3, 3>() * ray));
        }
        const auto quality = tracked ? tracked->quality : vision::TrackQuality{};
        char json[3072];
        std::snprintf(
            json, sizeof json,
            "{\"timestamp\":%.6f,\"data\":{"
            "\"loop/fps\":%.1f,"
            "\"detector/armors\":%zu,"
            "\"solver/solved\":%d,"
            "\"solver/max_px\":%.4f,\"solver/dual\":%d,\"solver/cost_gap_px2\":%.5f,"
            "\"solver/depth_sigma_m\":%.5f,\"solver/yaw_sigma_deg\":%.3f,"
            "\"gimbal/sample_gap_ms\":%.3f,"
            "\"assoc/invalid\":%d,\"assoc/unit\":%d,\"assoc/angle\":%d,\"assoc/distance\":%d,"
            "\"assoc/rejected_nis\":%d,\"assoc/max_nis\":%.4f,"
            "\"assoc/duplicate\":%d,\"assoc/update_failed\":%d,\"assoc/accepted\":%d,\"assoc/alt\":%d,"
            "\"target/dist\":%.4f,"
            "\"target/x\":%.4f,\"target/y\":%.4f,\"target/z\":%.4f,"
            "\"target/yaw_deg\":%.3f,\"target/pitch_deg\":%.3f,"
            "\"predict/dist\":%.4f,"
            "\"predict/theta_deg\":%.3f,\"predict/omega_deg\":%.3f,"
            "\"predict/r0\":%.4f,\"predict/r1\":%.4f,\"predict/dy\":%.4f,"
            "\"predict/state\":%d,\"predict/unseen_ms\":%.1f,"
            "\"quality/noise_scale\":%.4f,\"quality/ca_weight\":%.4f,"
            "\"quality/r0_sigma_m\":%.5f,\"quality/r1_sigma_m\":%.5f,\"quality/dy_sigma_m\":%.5f,"
            "\"quality/omega_sigma_rad_s\":%.5f,\"quality/geometry\":%d,\"quality/rotation\":%d,"
            "\"quality/observed\":%d,"
            "\"tx/mode\":%d,"
            "\"tx/yaw_deg\":%.3f,\"tx/pitch_deg\":%.3f,\"tx/dist\":%.4f,"
            "\"tx/yaw_vel_deg\":%.3f,\"tx/yaw_acc_deg\":%.3f,"
            "\"tx/pitch_vel_deg\":%.3f,\"tx/pitch_acc_deg\":%.3f,"
            "\"tx/shoot\":%d,\"tx/is_empty\":%d,"
            "\"gimbal/yaw_deg\":%.3f,\"gimbal/pitch_deg\":%.3f,"
            "\"gimbal/yaw_vel_deg\":%.3f,\"gimbal/pitch_vel_deg\":%.3f,"
            "\"err/yaw_deg\":%.3f,\"err/pitch_deg\":%.3f,"
            "\"gimbal/bullet_speed\":%.2f}}",
            time_s, 1 / dt, armors.size(), measured ? 1 : 0,
            measured ? measured->max_error : 0.0, dual ? 1 : 0,
            dual ? std::abs(measured->cost - measured->alternative.cost) : 0.0, depth_sigma,
            measured ? std::sqrt(measured->covariance(3, 3)) * rad2deg : 0.0,
            attitude.sample_gap_s < 0 ? -1.0 : attitude.sample_gap_s * 1000,
            stats.invalid, stats.wrong_unit, stats.angle, stats.distance,
            stats.rejected_nis, stats.max_nis, stats.duplicate,
            stats.rejected_update, stats.accepted, stats.alternatives,
            measured ? measured->xyz.norm() : 0.0,
            measured ? measured->xyz.x() : 0.0, measured ? measured->xyz.y() : 0.0,
            measured ? measured->xyz.z() : 0.0, target_yaw, target_pitch,
            tracked ? tracked->armor(0.0).norm() : 0.0,
            tracked ? tracked->theta * rad2deg : 0.0,
            tracked ? tracked->omega * rad2deg : 0.0,
            tracked ? tracked->radii[0] : 0.0, tracked ? tracked->radii[1] : 0.0,
            tracked ? tracked->dy : 0.0, tracked ? static_cast<int>(tracked->state) : 0,
            tracked ? tracked->unseen_s * 1000 : 0.0,
            quality.noise_scale, quality.ca_weight,
            quality.radius_sigma[0], quality.radius_sigma[1], quality.dy_sigma, quality.omega_sigma,
            quality.geometry_ready, quality.rotation_ready, quality.observed,
            mode, cmd_yaw, cmd_pitch,
            command.distance, cmd_yaw_vel, cmd_yaw_acc, cmd_pitch_vel, cmd_pitch_acc,
            command.shoot ? 1 : 0, command.is_empty ? 1 : 0, gimbal_yaw, gimbal_pitch,
            gimbal_yaw_vel, gimbal_pitch_vel, cmd_yaw - gimbal_yaw, cmd_pitch - gimbal_pitch,
            gimbal.bullet_speed());
        plotter.send(json);

        for (const auto &armor : armors) // 亮绿：本帧检测且解算成功
        {
            if (armor.solved)
                vision::draw_quad(frame.img, armor.corners, vision::color_detected);
        }

        if (tracked) // 深绿：滤波后每块板的位置
            for (int i = 0; i < vision::Target::armor_count; ++i)
                vision::draw_quad(
                    frame.img, solver.project(tracked->armor(0.0, i), tracked->armor_yaw(0.0, i)),
                    vision::color_tracked);

        // 指令方向在瞄准距离处的装甲板位置，归零期没有距离，取 5m 兜底
        const double distance = command.distance > 0.0 ? command.distance : 5.0;
        const Eigen::Vector3d aim =
            vision::direction_of(command.yaw, command.pitch) * distance;
        const Eigen::Vector3d now = tracked ? tracked->armor(0.0) : aim; // 无目标时退化到自身
        const auto box = solver.project(now + lead_scale * (aim - now), command.armor_yaw);
        vision::draw_quad(frame.img, box, vision::color_hit); // 红框：击打位置

        const auto at = vision::center_of(box);
        cv::circle(frame.img, at, 10, vision::color_hit, 2); // 红圈红叉：击打点
        cv::line(frame.img, at - cv::Point2f(16, 0), at + cv::Point2f(16, 0), vision::color_hit, 1);
        cv::line(frame.img, at - cv::Point2f(0, 16), at + cv::Point2f(0, 16), vision::color_hit, 1);

        cv::putText(frame.img,
                    cv::format("yaw %+.2f  pitch %+.2f  d %.2f  %s", cmd_yaw, cmd_pitch,
                               command.distance, state),
                    at + cv::Point2f(-200, 34), cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text,
                    2);
        cv::putText(frame.img,
                    cv::format("mode %d  shoot %d  empty %d", mode, command.shoot ? 1 : 0,
                               command.is_empty ? 1 : 0),
                    at + cv::Point2f(-200, 66), cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text,
                    2);

        cv::imshow("auto_aim_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
