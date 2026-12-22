#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <future>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include <opencv2/highgui.hpp>

#include "camera.hpp"

namespace
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Stats
{
    unsigned processed = 0;
    unsigned skipped = 0;
    unsigned displayed = 0;
    unsigned missing = 0;
    unsigned periods = 0;
    Clock::duration device_elapsed{};

    void report(double seconds) const
    {
        if (device_elapsed > Clock::duration::zero())
            std::printf("采集 %.2f FPS", periods / std::chrono::duration<double>(device_elapsed).count());
        else
            std::printf("采集 -- FPS");
        std::printf(" | 处理 %.2f FPS | 显示 %.2f FPS | 取帧缺失 %u | 预览跳过 %u\n",
                    processed / seconds, displayed / seconds, missing, skipped);
        std::fflush(stdout);
    }
};
} // namespace

int main(int argc, char *argv[])
try
{
    const bool preview = argc == 2;
    if (!preview && (argc != 3 || std::string_view(argv[2]) != "--no-display"))
    {
        std::fprintf(stderr, "用法：%s <配置文件> [--no-display]\n", argv[0]);
        return 1;
    }

    const char *window = "img";
    if (preview)
        cv::namedWindow(window, cv::WINDOW_NORMAL);
    vision::Camera camera(argv[1]);

    std::mutex mutex;
    Stats stats;
    cv::Mat latest;
    bool pending = false;
    std::atomic_bool stop{false};
    auto start = Clock::now();
    auto worker = std::async(std::launch::async, [&] {
        vision::Frame frame;
        unsigned number = 0, previous = 0;
        Clock::time_point last{};
        while (camera.read(frame, number, stop))
        {
            std::lock_guard<std::mutex> lock(mutex);
            // 帧号回退或时间戳重置时重新建立基准，跨统计窗口保留上一帧。
            if (last != Clock::time_point{} && number > previous && frame.timestamp > last)
            {
                stats.periods += number - previous;
                stats.missing += number - previous - 1;
                stats.device_elapsed += frame.timestamp - last;
            }
            previous = number;
            last = frame.timestamp;
            ++stats.processed;
            if (preview)
            {
                if (pending)
                    ++stats.skipped;
                std::swap(latest, frame.img);
                pending = true;
            }
        }
    });

    try
    {
        cv::Mat display;
        while (worker.wait_for(0ms) != std::future_status::ready)
        {
            bool fresh = false;
            Stats snapshot;
            double seconds = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                const auto now = Clock::now();
                if (now - start >= 1s)
                {
                    seconds = std::chrono::duration<double>(now - start).count();
                    snapshot = std::exchange(stats, Stats{});
                    start = now;
                }
                if (pending)
                {
                    std::swap(display, latest);
                    pending = false;
                    fresh = true;
                    ++stats.displayed;
                }
            }
            if (seconds > 0)
                snapshot.report(seconds);
            if (!preview)
            {
                std::this_thread::sleep_for(10ms);
                continue;
            }
            if (fresh)
                cv::imshow(window, display);
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27)
                break;
        }
    }
    catch (...)
    {
        stop = true;
        throw;
    }
    stop = true;
    worker.get();
    return 0;
}
catch (const std::exception &e)
{
    std::fprintf(stderr, "[Camera] %s\n", e.what());
    return 1;
}
