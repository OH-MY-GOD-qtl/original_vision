// 解算、跟踪和瞄准共用图像的曝光中点时间戳。
#include <string>

#include "aimer.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "gimbal.hpp"
#include "solver.hpp"
#include "tracker.hpp"

int main(int, char **argv)
{
    const std::string config_path = argv[1];

    vision::Camera camera(config_path);
    vision::Solver solver(config_path);
    vision::Detector detector(config_path);
    vision::Tracker tracker(config_path);
    vision::Aimer aimer(config_path);
    vision::Gimbal gimbal(config_path);

    vision::Frame frame;

    for (;;)
    {
        camera.read(frame);
        gimbal.read();

        // 用曝光时刻的姿态补偿相机运动。
        const auto exposure_pose = gimbal.attitude_at(frame.timestamp);
        solver.set_attitude(exposure_pose.yaw, exposure_pose.pitch);

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors)
            solver.solve(armor); // 跟踪器会跳过未解算成功的装甲板。

        const auto target = tracker.track(armors, frame.timestamp);

        // 对准判断使用本轮串口读取到的最新姿态。
        const auto command =
            aimer.aim(target, gimbal.bullet_speed(), gimbal.yaw(), gimbal.pitch(), frame.timestamp);
        gimbal.send(command);
    }
}
