// 离线工具回归：检查时间单位、无效帧间隔、分位数下标和原始采样顺序。
#include <chrono>
#include <stdexcept>
#include <vector>

#include "tools/statistics.hpp"
#include "tools/timing.hpp"

int main()
{
    using namespace std::chrono_literals;
    const std::chrono::steady_clock::time_point start{2s};
    const auto end = start + 1250us;
    if (vision::timestamp_s(start) != 2 || vision::timestamp_ms(end) != 2001.25 ||
        vision::elapsed_ms(start, end) != 1.25 || vision::elapsed_ms(end, start) != -1.25 ||
        vision::frame_rate(start, end) != 800 || vision::frame_rate(start, start) != 0 ||
        vision::frame_rate(end, start) != 0)
        throw std::runtime_error("时间换算或帧率错误");

    std::vector<double> samples{4, 2, 1, 3};
    const auto summary = vision::sample_summary(samples);
    if (summary.min != 1 || summary.median != 3 || summary.max != 4 ||
        samples != std::vector<double>{4, 2, 1, 3})
        throw std::runtime_error("上中位数或采样顺序错误");

    samples.clear();
    for (int i = 99; i >= 0; --i)
        samples.push_back(i);
    for (int p : {0, 50, 90, 95, 99})
        if (vision::percentile(samples, p) != p)
            throw std::runtime_error("分位数下标错误");
    if (vision::percentile(samples, 100) != 99 || vision::percentile({-2}, 95) != -2 ||
        vision::sample_summary({1, 2, 1}).median != 1)
        throw std::runtime_error("分位数边界错误");

    for (int p : {-1, 50, 101})
    {
        try
        {
            vision::percentile(p == 50 ? std::vector<double>{} : samples, p);
        }
        catch (const std::invalid_argument &)
        {
            continue;
        }
        throw std::runtime_error("接受了空样本或越界百分比");
    }
}
