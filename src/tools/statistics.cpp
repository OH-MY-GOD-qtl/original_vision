#include "tools/statistics.hpp"

#include <algorithm>
#include <stdexcept>

namespace
{
double select_percentile(std::vector<double> &samples, int p)
{
    if (samples.empty() || p < 0 || p > 100)
        throw std::invalid_argument("分位数需要非空样本且百分比在 [0, 100] 内");
    const auto index = std::min(samples.size() - 1, samples.size() * p / 100);
    const auto value = samples.begin() + index;
    std::nth_element(samples.begin(), value, samples.end());
    return *value;
}
} // namespace

namespace vision
{

double percentile(std::vector<double> samples, int p)
{
    return select_percentile(samples, p);
}

SampleSummary sample_summary(std::vector<double> samples)
{
    const double median = select_percentile(samples, 50);
    const auto [low, high] = std::minmax_element(samples.begin(), samples.end());
    return {*low, median, *high};
}

} // namespace vision
