// 开火门真机工具：miss / on_target / shoot 上屏并推 PlotJuggler，下发跟随指令，按 q 退出
// 量 fire_miss_mm 看这一屏：近 100 帧中位数是稳态偏差，最大值是对准瞬间的抖动
// 云台姿态靠串口回传，无回传时用零姿态，miss 仅供模拟
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "aimer.hpp"
#include "angle.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "../gimbal/serial_args.hpp"
#include "tools/plotter.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "tools/viz.hpp"

namespace
{

using vision::rad2deg;         // 上屏才转度
constexpr size_t window = 100; // miss 滑动窗口，165fps 下约 0.6 秒

// 近段最大值与中位数，两数就能看出稳态偏差和抖动
std::pair<double, double> max_and_median(std::vector<double> v)
{
    if (v.empty())
        return {0.0, 0.0}; // 还没见过目标
    std::sort(v.begin(), v.end());
    return {v.back(), v[v.size() / 2]};
}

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

    cv::namedWindow("aimer_test", cv::WINDOW_NORMAL);

    std::vector<double> misses; // 最近 window 帧的 miss，mm；只统计有目标的帧
    bool fired = false;         // 上一帧的 shoot，用来看翻转时刻

    vision::Frame frame;
    while (true)
    {
        camera.read(frame);
        gimbal.read();
        const auto attitude = gimbal.attitude_at(frame.timestamp);
        solver.set_attitude(attitude.yaw, attitude.pitch);

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors)
            solver.solve(armor);

        const auto tracked = tracker.track(armors, frame.timestamp);
        const auto command = aimer.aim(tracked, gimbal.bullet_speed(), gimbal.yaw(),
                                       gimbal.pitch(), frame.timestamp);

        auto follow = command;
        follow.shoot = false; // 保留开火门计算结果供观察，实际只发跟随指令
        gimbal.send(follow);

        if (!command.is_empty) // 丢失期 miss 恒为 0，混进来会把中位数拉低
        {
            misses.push_back(command.miss * 1000.0);
            if (misses.size() > window)
                misses.erase(misses.begin());
        }
        const auto [miss_max, miss_med] = max_and_median(misses);

        const double miss_mm = command.miss * 1000.0;
        const auto actual = vision::direction_of(gimbal.yaw(), gimbal.pitch());
        const auto desired = vision::direction_of(command.yaw, command.pitch);
        const double gimbal_err_deg =
            std::atan2(actual.cross(desired).norm(), actual.dot(desired)) * rad2deg;
        const double aim_ms = command.aim_s * 1000.0;
        const int mode = vision::Gimbal::mode_of(follow);

        if (command.shoot != fired) // 翻转时刻打一行，配合曲线看阈值
        {
            fired = command.shoot;
            std::printf("%s  miss %.1f mm  aim %.0f ms  d %.2f m\n", fired ? "gate open" : "gate closed",
                        miss_mm, aim_ms, command.distance);
        }

        char json[512];
        std::snprintf(json, sizeof json,
                      "{\"timestamp\":%.6f,\"data\":{"
                      "\"fire/miss_mm\":%.2f,\"fire/miss_med_mm\":%.2f,\"fire/miss_max_mm\":%.2f,"
                      "\"fire/gimbal_err_deg\":%.3f,\"fire/aim_ms\":%.1f,\"fire/shoot\":%d,"
                      "\"tx/mode\":%d,\"tx/dist\":%.4f}}",
                      std::chrono::duration<double>(frame.timestamp.time_since_epoch()).count(),
                      miss_mm, miss_med, miss_max, gimbal_err_deg, aim_ms, command.shoot ? 1 : 0,
                      mode, command.distance);
        plotter.send(json);

        for (const auto &armor : armors) // 绿框：本帧检测且解算成功
        {
            if (armor.solved)
                vision::draw_quad(frame.img, armor.corners, vision::color_detected);
        }

        if (vision::has_aim_marker(command)) // 红框：指令方向在弹道长度处的击打位置
        {
            const Eigen::Vector3d aim = aimer.aim_point(command);
            vision::draw_quad(frame.img, solver.project(aim, command.armor_yaw),
                              vision::color_hit);
        }

        cv::putText(frame.img,
                    cv::format("miss %6.1f mm  gimbal err %5.2f deg  d %.2f m", miss_mm,
                               gimbal_err_deg, command.distance),
                    cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        cv::putText(frame.img,
                    cv::format("aim %4.0f ms  gate %s  TX mode %d", aim_ms,
                               command.shoot ? "open" : "closed", mode),
                    cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        cv::putText(frame.img,
                    cv::format("last %zu: med %.1f  max %.1f mm", misses.size(), miss_med,
                               miss_max),
                    cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);

        cv::imshow("aimer_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
