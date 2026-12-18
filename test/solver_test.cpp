// 真机解算测试：绿框解算成功，橙框解算失败，洋红线为板面法线，按 q 退出
// 终端打印每块板的距离 / 世界坐标 / 角度 / 重投影误差，并统计静止目标的噪声
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "angle.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "gimbal.hpp"
#include "solver.hpp"
#include "viz.hpp"

namespace
{

constexpr int sample_count = 100; // 噪声统计窗口，165fps 下约 0.6 秒；量的时候要把板子固定住
using vision::rad2deg;            // 上屏才转度

// 均值与总体标准差
void print_stats(const std::vector<double> &samples, const char *name, const char *unit)
{
    double mean = 0.0;
    for (const double x : samples)
        mean += x;
    mean /= samples.size();

    double sq = 0.0;
    for (const double x : samples)
        sq += (x - mean) * (x - mean);

    std::printf("  %-4s %.4f +- %.4f %s\n", name, mean, std::sqrt(sq / samples.size()), unit);
}

// 每批取 100 个只有一块板的检测帧，拒绝也计入分母。角度围绕首帧展开
struct Samples
{
    int total = 0;
    std::vector<double> x, y, z, distances, yaws, boards, pitches, rolls;

    static void add_angle(std::vector<double> &samples, double angle)
    {
        const double base = samples.empty() ? angle : samples.front();
        samples.push_back(base + std::remainder(angle - base, 360.0));
    }

    void add(const vision::Armor &armor)
    {
        if (armor.solved)
        {
            x.push_back(armor.xyz.x());
            y.push_back(armor.xyz.y());
            z.push_back(armor.xyz.z());
            distances.push_back(armor.xyz.norm());
            add_angle(yaws, vision::angles_of(armor.xyz).x() * rad2deg);
            add_angle(boards, armor.yaw * rad2deg);
            pitches.push_back(armor.pitch * rad2deg);
            add_angle(rolls, armor.roll * rad2deg);
        }
        if (++total < sample_count)
            return;
        std::printf("单板解算成功 %zu/%d\n", x.size(), total);
        if (!x.empty())
        {
            print_stats(x, "x", "m");
            print_stats(y, "y", "m");
            print_stats(z, "z", "m");
            print_stats(distances, "dist", "m");
            print_stats(yaws, "yaw", "deg");
            print_stats(boards, "board_yaw", "deg");
            print_stats(pitches, "board_pitch", "deg");
            print_stats(rolls, "board_roll", "deg");
        }
        *this = {};
    }
};

void show_measurement(cv::Mat &image, const vision::Solver &solver, const vision::Armor &armor,
                      size_t i)
{
    vision::draw_quad(image, armor.corners, vision::color_detected);

    const cv::Point2f center = vision::center_of(armor.corners);
    const Eigen::Vector2d angles = vision::angles_of(armor.xyz);
    const double yaw = angles.x() * rad2deg;
    const double pitch = angles.y() * rad2deg;
    const double board = armor.yaw * rad2deg;
    const double board_pitch = armor.pitch * rad2deg;
    const double board_roll = armor.roll * rad2deg;

    // 洋红线为板面朝外法线，沿法线自转只改变四角
    const Eigen::Vector3d normal = vision::direction_of(armor.yaw, armor.pitch);
    const auto tail = solver.project(armor.xyz + 0.15 * normal, armor.yaw, armor.pitch, armor.roll);
    const cv::Point2f tip = vision::center_of(tail);
    cv::line(image, center, tip, vision::color_normal, 2);

    cv::circle(image, center, 4, vision::color_detected, -1);
    const std::string text = cv::format("%.2fm board Y%.1f P%.1f R%.1f", armor.xyz.norm(), board,
                                        board_pitch, board_roll);
    cv::putText(image, text, center, cv::FONT_HERSHEY_SIMPLEX, 0.8, vision::color_text, 2);

    const double reproj_err = solver.reproj_error(armor);
    const Eigen::Vector4d sigma = armor.covariance.diagonal().cwiseSqrt();

    std::printf("#%zu %.4fm xyz(%.4f %.4f %.4f) yaw %.2f pitch %.2f "
                "board_yaw %.2f board_pitch %.2f board_roll %.2f "
                "repr %.2fpx sigma_xyz(%.4f %.4f %.4f)m sigma_board_yaw %.2fdeg\n",
                i, armor.xyz.norm(), armor.xyz.x(), armor.xyz.y(), armor.xyz.z(), yaw, pitch, board,
                board_pitch, board_roll, reproj_err, sigma.x(), sigma.y(), sigma.z(),
                sigma.w() * rad2deg);
}

} // namespace

int main(int argc, char *argv[])
{
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--gimbal"))
    {
        std::fprintf(stderr, "用法：solver_test configs/auto_aim.yaml [--gimbal]\n");
        return 1;
    }
    const std::string config_path = argv[1];

    vision::Camera camera(config_path);
    vision::Detector detector(config_path);
    vision::Solver solver(config_path);
    std::optional<vision::Gimbal> gimbal; // 默认仍可只接相机
    if (argc == 3)
        gimbal.emplace(config_path); // 只读姿态，不下发指令

    vision::Frame frame;
    cv::namedWindow("solver_test", cv::WINDOW_NORMAL);

    Samples samples;

    while (true)
    {
        camera.read(frame);
        if (gimbal)
        {
            gimbal->read();
            const auto attitude = gimbal->attitude_at(frame.timestamp);
            solver.set_attitude(attitude.yaw, attitude.pitch);
        }

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors) // 与总链路一致：检测完立刻解算
            solver.solve(armor);

        if (armors.size() == 1)
            samples.add(armors.front());
        for (size_t i = 0; i < armors.size(); ++i)
        {
            const vision::Armor &armor = armors[i];
            if (!armor.solved)
            {
                vision::draw_quad(frame.img, armor.corners, vision::color_rejected);
                continue;
            }

            show_measurement(frame.img, solver, armor, i);
        }

        cv::imshow("solver_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
