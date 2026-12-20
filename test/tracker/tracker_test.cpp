// 真机跟踪测试：绿框检测，深绿框滤波后位置，红框红点击打位置，按 q 退出
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "aimer.hpp"
#include "angle.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "../gimbal/serial_args.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "viz.hpp"

namespace
{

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

    cv::namedWindow("tracker_test", cv::WINDOW_NORMAL);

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

        auto command = aimer.aim(tracked, gimbal.bullet_speed(), gimbal.yaw(), gimbal.pitch(),
                                 frame.timestamp);
        command.shoot = false; // 仅下发跟随指令
        gimbal.send(command);

        for (const auto &armor : armors) // 绿框：本帧检测且解算成功
        {
            if (!armor.solved)
                continue;
            vision::draw_quad(frame.img, armor.corners, vision::color_detected);
        }

        if (tracked)
        {
            // 两组板在不同高度绕同一竖轴旋转。
            for (int group = 0; group < 2; ++group)
            {
                std::vector<cv::Point> ring;
                for (int i = 0; i < 36; ++i)
                {
                    const double a = i * vision::pi / 18;
                    const double r = tracked->radii[group];
                    const Eigen::Vector3d local(r * std::sin(a),
                                                vision::Target::height_factor(group) * tracked->dy,
                                                r * std::cos(a));
                    const auto corners = solver.project(tracked->center + local, a);
                    const cv::Point2f point = vision::center_of(corners);
                    ring.emplace_back(cvRound(point.x), cvRound(point.y));
                }
                cv::polylines(frame.img, ring, true, vision::color_ring, 1);
            }
            const auto middle = solver.project(tracked->center, tracked->theta);
            const cv::Point2f center = vision::center_of(middle);
            cv::circle(frame.img, center, 3, vision::color_center, -1);

            for (int i = 0; i < vision::Target::armor_count; ++i) // 深绿：滤波后每块板的位置
                vision::draw_quad(
                    frame.img, solver.project(tracked->armor(0.0, i), tracked->armor_yaw(0.0, i)),
                    vision::color_tracked);

            // 击打位置：交给 Aimer 算，工具不重复弹道
            const Eigen::Vector3d aim =
                vision::direction_of(command.yaw, command.pitch) * command.distance;
            const auto future =
                solver.project(tracked->armor(0.0) + lead_scale * (aim - tracked->armor(0.0)),
                               command.armor_yaw); // 朝向用 Aimer 选中的那块板
            vision::draw_quad(frame.img, future, vision::color_hit); // 红：击打位置

            const cv::Point2f ahead = vision::center_of(future);
            cv::circle(frame.img, ahead, 4, vision::color_hit, -1); // 红点：击打点

            cv::putText(frame.img,
                        cv::format("%s %.0fms v=%.2f w=%.2f r=%.0f/%.0f dy=%.0fmm",
                                   vision::track_label(tracked->state), tracked->unseen_s * 1000,
                                   tracked->velocity.norm(), tracked->omega,
                                   tracked->radii[0] * 1000, tracked->radii[1] * 1000,
                                   tracked->dy * 1000),
                        ahead, cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        }

        cv::imshow("tracker_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
