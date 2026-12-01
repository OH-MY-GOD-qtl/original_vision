// 标定：OpenCV 线程数扫描，换机后重跑一遍把最优值填回 yaml 的 opencv_threads
// 用法：./build/calibration/thread_scan configs/auto_aim.yaml（目标摆在画面里）
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#include "camera.hpp"
#include "detector.hpp"

int main(int, char *argv[])
{
    const std::string path = argv[1];

    vision::Camera camera(path);     // 构造里已预热并对好时
    vision::Detector detector(path); // 构造里已按 yaml 设过线程数

    vision::Frame frame;
    camera.read(frame);
    const cv::Mat img = frame.img; // 固定一张：各线程数跑的是同一份内容，可比
    std::printf("yaml 设定 %d 线程，画面里 %zu 块装甲板\n", cv::getNumThreads(),
                detector.detect(img).size());

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    double best_ms = 1e9;
    int best_threads = 0;
    for (int threads = 0; threads <= hw; ++threads) // 0 表示关掉 OpenCV 并行
    {
        cv::setNumThreads(threads);
        for (int i = 0; i < 20; ++i) // 预热：把线程池拉起来
            detector.detect(img);
        const int n = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i)
            detector.detect(img);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n;
        std::printf("threads=%2d  %6.3f ms/帧\n", threads, ms);
        if (ms < best_ms)
        {
            best_ms = ms;
            best_threads = threads;
        }
    }
    std::printf("最优：%d 线程 %.3f ms/帧\n", best_threads, best_ms);
}
