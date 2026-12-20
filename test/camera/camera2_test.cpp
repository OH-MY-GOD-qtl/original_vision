#include <chrono>
#include <cstdio>
#include <exception>

#include <opencv2/highgui.hpp>

#include "camera2.hpp"

// 真机取流并显示帧率，按 q 退出
int main(int argc, char *argv[])
try
{
    if (argc != 2)
    {
        std::fprintf(stderr, "用法：%s <配置文件>\n", argv[0]);
        return 1;
    }

    vision::Camera2 camera(argv[1]);
    const char *window = "camera2_test";
    cv::namedWindow(window, cv::WINDOW_NORMAL);

    vision::Frame frame;
    camera.read(frame); // 首帧只用来定帧率基准
    auto last = frame.timestamp;
    do
    {
        camera.read(frame);
        const std::chrono::duration<double> dt = frame.timestamp - last;
        last = frame.timestamp;
        std::printf("%.2f fps\n", 1 / dt.count());
        cv::imshow(window, frame.img);
    } while (cv::waitKey(1) != 'q');
    return 0;
}
catch (const std::exception &e)
{
    std::fprintf(stderr, "[D435] %s\n", e.what());
    return 1;
}
