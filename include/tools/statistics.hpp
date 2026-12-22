#pragma once

#include <vector>

namespace vision
{

struct SampleSummary
{
    double min, median, max;
};

// 非空样本，p 为 0 到 100 的整数。沿用回归测试的零起始下标 floor(n*p/100)，P100 取最大值。
double percentile(std::vector<double> samples, int p);

// 非空样本取最小值、中位数和最大值。偶数个取上中位数，传入左值时不改变原序列。
SampleSummary sample_summary(std::vector<double> samples);

} // namespace vision
