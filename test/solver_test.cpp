// 真机解算测试：绿框为解算成功的装甲板，洋红线为板面法线，按 q 退出
// 终端打印每块板的距离 / 世界坐标 / 角度 / 重投影误差，并统计静止目标的噪声
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "angle.hpp"
#include "camera.hpp"
#include "detector.hpp"
#include "solver.hpp"
#include "viz.hpp"

namespace
{

constexpr int sample_count = 100; // 噪声统计窗口，165fps 下约 0.6 秒；量的时候要把板子固定住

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

} // namespace

int main(int, char *argv[])
{
    const std::string config_path = argv[1];

    vision::Camera camera(config_path);
    vision::Detector detector(config_path);
    vision::Solver solver(config_path);

    vision::Frame frame;
    cv::namedWindow("solver_test", cv::WINDOW_NORMAL);

    std::vector<double> dists; // 静止目标的测距样本
    std::vector<double> yaws;  // 世界系 yaw 样本

    while (true)
    {
        camera.read(frame);

        auto armors = detector.detect(frame.img);
        for (auto &armor : armors) // 与总链路一致：检测完立刻解算
            solver.solve(armor);

        bool sampled = false; // 每帧只统计第一块解算成功的板
        for (size_t i = 0; i < armors.size(); ++i)
        {
            const vision::Armor &armor = armors[i];
            if (!armor.solved)
                continue; // 解算失败的不画

            vision::draw_quad(frame.img, armor.corners, vision::color_detected);

            const cv::Point2f center = vision::center_of(armor.corners);
            const Eigen::Vector2d angles = vision::angles_of(armor.xyz);
            const double yaw = angles.x() * 180 / CV_PI;
            const double pitch = angles.y() * 180 / CV_PI;
            const double board = armor.yaw * 180 / CV_PI;

            // 洋红线：板面法线，指向相机方向；它和装甲板方位一致说明角度解算对
            const Eigen::Vector3d normal(std::sin(armor.yaw), 0.0, std::cos(armor.yaw));
            const auto tail = solver.project(armor.xyz + 0.15 * normal, armor.yaw);
            const cv::Point2f tip = vision::center_of(tail);
            cv::line(frame.img, center, tip, cv::Scalar(255, 0, 255), 2);

            cv::circle(frame.img, center, 4, vision::color_detected, -1);
            const std::string text = cv::format("%.2fm yaw%.1f pitch%.1f board%.1f",
                                                armor.xyz.norm(), yaw, pitch, board);
            cv::putText(frame.img, text, center, cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        cv::Scalar(0, 255, 255), 2);

            // 解算结果重新投回像素，与检测角点的最大偏差就是 PnP 的重投影误差
            const auto reproj = solver.project(armor.xyz, armor.yaw);
            double reproj_err = 0.0;
            for (size_t k = 0; k < 4; ++k)
                reproj_err = std::max(reproj_err, double(cv::norm(reproj[k] - armor.corners[k])));

            std::printf("#%zu %.4fm xyz(%.4f %.4f %.4f) yaw %.2f pitch %.2f board %.2f "
                        "repr %.2fpx\n",
                        i, armor.xyz.norm(), armor.xyz.x(), armor.xyz.y(), armor.xyz.z(), yaw,
                        pitch, board, reproj_err);

            if (!sampled)
            {
                dists.push_back(armor.xyz.norm());
                yaws.push_back(yaw);
                sampled = true;
            }
        }

        if (dists.size() == sample_count) // 攒够一批打印一次，然后重新攒
        {
            print_stats(dists, "dist", "m");
            print_stats(yaws, "yaw", "deg");
            dists.clear();
            yaws.clear();
        }

        cv::imshow("solver_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
