// 真机检测测试：绿框为检出的装甲板，按 q 退出；顺带打印 detect 耗时
#include <chrono>
#include <cstdio>
#include <string>

#include <opencv2/highgui.hpp>

#include "camera2.hpp"
#include "detector.hpp"
#include "tools/viz.hpp"

namespace
{

// 两个时刻之间的毫秒数
double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

} // namespace

int main(int, char *argv[])
{
    const std::string config_path = argv[1];

    vision::Camera2 camera2(config_path);
    vision::Detector detector(config_path);

    vision::Frame frame;
    cv::namedWindow("detector2_test", cv::WINDOW_NORMAL);

    while (true)
    {
        camera2.read(frame);

        // 量的是生产路径本身：detect 内部写缓冲，不复制
        const auto t0 = std::chrono::steady_clock::now();
        const auto armors = detector.detect(frame.img);
        const auto t1 = std::chrono::steady_clock::now();

        for (const auto &armor : armors)
            vision::draw_quad(frame.img, armor.corners, vision::color_detected);

        std::printf("%zu armors  detect %.2f ms\n", armors.size(), ms(t0, t1));

        cv::imshow("detector2_test", frame.img);
        if (cv::waitKey(1) == 'q')
            break;
    }

    return 0;
}
