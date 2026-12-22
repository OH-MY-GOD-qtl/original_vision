// 采集棋盘格：预览异步检测，按 s 校验并保存当前原图，按 q 退出
// 用法：./build/calibration/capture configs/auto_aim.yaml configs/calibration.yaml assets/calib
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "board_region.hpp"
#include "camera.hpp"
#include "chessboard.hpp"

namespace
{
using namespace std::chrono_literals;

bool save_frame(const cv::Mat &image, cv::Size pattern, cv::Rect roi, const std::string &path)
{
    if (calibration::find_corners(image, pattern, roi).empty())
    {
        std::fprintf(stderr, "当前原图未找到 %dx%d 内角点，未保存\n", pattern.width,
                     pattern.height);
        return false;
    }
    if (!cv::imwrite(path, image))
    {
        std::fprintf(stderr, "写入失败 %s\n", path.c_str());
        return false;
    }
    if (!calibration::save_region(path, roi))
    {
        std::fprintf(stderr, "框选范围写入失败，撤销本次保存 %s\n", path.c_str());
        std::filesystem::remove(path);
        std::filesystem::remove(path + ".roi");
        return false;
    }
    std::printf("已保存 %s\n", path.c_str());
    return true;
}
} // namespace

int main(int argc, char *argv[])
{
    if (argc != 4)
    {
        std::fprintf(stderr, "用法：%s 相机配置 棋盘配置 保存目录\n", argv[0]);
        return 1;
    }
    const auto yaml = YAML::LoadFile(argv[2]);
    const cv::Size pattern(yaml["pattern_cols"].as<int>(), yaml["pattern_rows"].as<int>());
    const std::filesystem::path folder = argv[3];
    std::filesystem::create_directories(folder);
    const std::string win = "capture: s 存图, q 退出";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, 960, 720);

    vision::Camera camera(argv[1]);
    vision::Frame frame;
    calibration::ChessboardPreview preview(pattern, win);
    std::future<bool> saving;
    int index = 1;
    int saved = 0;
    std::string status;
    while (true)
    {
        camera.read(frame);
        if (saving.valid() && saving.wait_for(0ms) == std::future_status::ready)
        {
            const bool ok = saving.get();
            saved += ok;
            status = ok ? "saved" : "not saved";
        }

        cv::Mat view = frame.img.clone();
        const bool found = preview.draw(view);
        const auto text = cv::format("%s %dx%d  saved: %d  %s", found ? "match" : "search",
                                     pattern.width, pattern.height, saved, status.c_str());
        cv::putText(view, text, {20, 50}, cv::FONT_HERSHEY_SIMPLEX, 1.2,
                    found ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 2);
        cv::imshow(win, view);

        const int key = cv::waitKey(1);
        if (key == 'q')
            break;
        if (key != 's' || saving.valid() || preview.selecting())
            continue;

        // 按键时复制当前帧，后台复核原图。重新启动时跳过已有编号。
        std::filesystem::path path;
        do
        {
            path = folder / (std::to_string(index++) + ".jpg");
        } while (std::filesystem::exists(path) || std::filesystem::exists(path.string() + ".roi"));
        status = "checking";
        saving = std::async(std::launch::async, save_frame, frame.img.clone(), pattern,
                            preview.roi(), path.string());
    }
    if (saving.valid())
        saving.get();
    return 0;
}
