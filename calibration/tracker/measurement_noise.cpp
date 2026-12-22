// 离线读固定相机对静止单板的录像或 OpenCV 图片序列，不连接云台。
#include <cstdio>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "detector.hpp"
#include "measurement_noise.hpp"
#include "solver.hpp"

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::fprintf(stderr, "用法 measurement_noise configs/auto_aim.yaml video_or_sequence\n");
        return 1;
    }
    cv::VideoCapture video(argv[2]);
    if (!video.isOpened())
        return 1;
    vision::Detector detector(argv[1]);
    vision::Solver solver(argv[1]);
    const auto config = YAML::LoadFile(argv[1]);
    std::vector<vision::ArmorPose> samples;
    cv::Mat image;
    int frames = 0;
    while (video.read(image))
    {
        ++frames;
        auto armors = detector.detect(image);
        if (armors.size() != 1)
            continue;
        auto &armor = armors.front();
        solver.solve(armor);
        if (armor.solved)
            samples.push_back(armor);
    }
    const auto result = vision::estimate_noise(
        samples, config["track_max_angle_deg"].as<double>() * vision::deg2rad);
    std::printf("总帧数 %d，单板解算 %zu，保留 %zu\n", frames, samples.size(),
                result ? result->retained : 0);
    if (!result || result->retained < 100)
    {
        std::fprintf(stderr, "有效样本不足 100 帧\n");
        return 1;
    }
    std::printf("额外方差估计（0 表示未测出超过模型的方差）\n"
                "track_lateral_noise %.8g m²\ntrack_depth_noise %.8g m²\ntrack_yaw_noise %.8g rad²\n",
                result->lateral, result->depth, result->yaw);
}
