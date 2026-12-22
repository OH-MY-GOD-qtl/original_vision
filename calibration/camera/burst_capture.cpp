// 标定：预览时按 q 退出，按 s 开始定时连拍，拍满 300 张自动退出
// 用法：./build/calibration/burst_capture configs/auto_aim.yaml
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "camera.hpp"

int main(int, char *argv[])
{
    const std::string config_path = argv[1]; // 相机参数，和总链路共用同一份

    // 保留工具分目录前的 calibration/img/，不随启动目录变化
    const auto folder = std::filesystem::path(__FILE__).parent_path().parent_path() / "img";
    std::filesystem::create_directories(folder);

    const std::string win = "burst_capture: s 开始, q 退出";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, 960, 720);

    vision::Camera camera(config_path);
    vision::Frame frame;

    while (true) // 先预览，按 s 才开始计时
    {
        camera.read(frame);
        cv::imshow(win, frame.img);
        const int key = cv::waitKey(1);
        if (key == 'q')
            return 0;
        if (key == 's')
            break;
    }

    constexpr int total = 300;
    constexpr auto interval = std::chrono::milliseconds(200); // 5 张/秒

    auto last = std::chrono::steady_clock::time_point{}; // 零点，首帧必存
    for (int count = 0; count < total;)
    {
        camera.read(frame); // 每帧都取，SDK 缓冲不留旧帧
        cv::imshow(win, frame.img);
        cv::waitKey(1); // 连拍期间只刷窗口，不读键
        if (frame.timestamp - last < interval)
            continue;

        last = frame.timestamp; // 按曝光中点计时，不受存图耗时影响
        ++count;
        const std::filesystem::path path = folder / (std::to_string(count) + ".jpg");
        cv::imwrite(path.string(), frame.img);
        std::printf("[%d/%d] %s\n", count, total, path.c_str());
    }

    std::printf("连拍完成，共 %d 张\n", total);
    return 0;
}
