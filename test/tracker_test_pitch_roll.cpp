// 板面姿态诊断：画出检测到的完整板姿态三轴，并与 yaw-only 跟踪模型对照，按 q 退出
// 装正时 roll 应约为 0、n_pitch 应约为 +22°（armor_tilt_deg - 90）；偏离就说明板子歪了
// 深绿框的圆心来自滤波器，圆盘与板姿态用最近一帧观测到的机体倾斜
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include <opencv2/opencv.hpp>

#include "camera.hpp"
#include "detector.hpp"
#include "gimbal.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "viz.hpp"

int main(int, char *argv[])
{
    const std::string config_path = argv[1];

    vision::Camera camera(config_path);
    vision::Detector detector(config_path);
    vision::Solver solver(config_path);
    vision::Tracker tracker(config_path);
    vision::Gimbal gimbal(config_path);

    // 板面三轴的配色：模型 x / y / z 在世界系的方向
    const cv::Scalar axis_color[3] = {cv::Scalar(255, 255, 0), cv::Scalar(255, 0, 255),
                                      cv::Scalar(0, 128, 255)};

    cv::namedWindow("tracker_test_pitch_roll", cv::WINDOW_NORMAL);

    Eigen::Matrix3d body_rotation = Eigen::Matrix3d::Identity(); // 最近一帧推断出的倾斜，丢失时沿用

    vision::Frame frame;
    while (true)
    {
        camera.read(frame);
        gimbal.read();
        solver.set_attitude(gimbal.yaw(), gimbal.pitch());

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors)
            solver.solve(armor);

        auto tracked = tracker.track(armors, frame.timestamp);

        bool attitude_taken = false; // 完整姿态只取本帧第一块板，四块板刚性连在一起
        for (size_t i = 0; i < armors.size(); ++i)
        {
            const vision::Armor &armor = armors[i];
            if (!armor.solved)
                continue; // 解算失败的不画

            vision::draw_quad(frame.img, armor.corners, vision::color_detected); // 绿框：本帧检测

            const cv::Point2f center = vision::center_of(armor.corners);
            const Eigen::Vector3d x_axis = armor.rotation.col(0); // 板面横向
            const Eigen::Vector3d z_axis = armor.rotation.col(2); // 指向板内

            // 三根轴就是 rotation 的三列：列 k 是模型轴 e_k 在世界系的像
            for (int k = 0; k < 3; ++k)
            {
                const Eigen::Vector3d tip = armor.xyz + 0.2 * armor.rotation.col(k);
                cv::line(frame.img, center, vision::center_of(solver.project(tip, armor.yaw)),
                         axis_color[k], 2);
            }

            // 俯仰正为向上，装正时应等于 armor_tilt_deg - 90
            const Eigen::Vector3d normal = -z_axis; // 模型 +z 指向板内，取负才是朝外
            const double n_pitch = -std::asin(normal.y()) * 180 / CV_PI;

            // 板面横向轴偏离水平面的角度，装正时为 0
            const double roll = std::asin(x_axis.y()) * 180 / CV_PI;

            // 用 yaw-only 模型重建四个角点，偏差就是跟踪模型丢掉的那部分姿态
            const auto reproj = solver.project(armor.xyz, armor.yaw);
            double repr = 0.0;
            for (size_t c = 0; c < 4; ++c)
                repr = std::max(repr, double(cv::norm(reproj[c] - armor.corners[c])));

            std::printf("#%zu %.4fm roll %+.2f  n_pitch %+.2f  repr %.2fpx\n", i, armor.xyz.norm(),
                        roll, n_pitch, repr);

            if (!attitude_taken) // 用本帧第一块板推断机体倾斜
            {
                const double a = armor.yaw + 3.14159265358979323846; // 模型 +z 指向板内
                const Eigen::Matrix3d level =
                    Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY()).toRotationMatrix();
                body_rotation = armor.rotation * level.transpose(); // 除掉方位角，剩下的就是倾斜
                attitude_taken = true;
            }
        }

        if (tracked) // 深绿：滤波器的圆心与转角，叠上最近一帧观测到的机体倾斜
        {
            tracked->body_rotation = body_rotation;
            for (int i = 0; i < tracked->count; ++i)
                vision::draw_quad(
                    frame.img,
                    solver.project(tracked->armor(0.0, i), tracked->armor_rotation(0.0, i)),
                    vision::color_tracked);
        }

        cv::imshow("tracker_test_pitch_roll", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
