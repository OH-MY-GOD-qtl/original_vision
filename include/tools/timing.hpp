#pragma once

#include <chrono>

namespace vision
{

inline double elapsed_ms(std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// 以相邻帧的曝光中点计算瞬时帧率。重复或倒序的时间戳没有有效帧率。
inline double frame_rate(std::chrono::steady_clock::time_point previous,
                         std::chrono::steady_clock::time_point current)
{
    const std::chrono::duration<double> interval = current - previous;
    return interval.count() > 0 ? 1.0 / interval.count() : 0.0;
}

// PlotJuggler 使用同一单调时钟的秒数，不能当作墙上时间。
inline double timestamp_s(std::chrono::steady_clock::time_point stamp)
{
    return std::chrono::duration<double>(stamp.time_since_epoch()).count();
}

inline double timestamp_ms(std::chrono::steady_clock::time_point stamp)
{
    return std::chrono::duration<double, std::milli>(stamp.time_since_epoch()).count();
}

} // namespace vision
