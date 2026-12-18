#pragma once

#include <chrono>

#include <opencv2/core.hpp>

namespace vision
{

// 同一帧的 BGR 图像与曝光中点时刻
struct Frame
{
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
};

} // namespace vision
