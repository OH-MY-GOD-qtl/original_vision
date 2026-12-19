#pragma once

#include <array>

#include <opencv2/imgproc.hpp>

#include "target.hpp"

namespace vision
{

inline const char *track_label(TrackState state)
{
    switch (state)
    {
    case TrackState::Detecting:
        return "detecting";
    case TrackState::Tracking:
        return "tracking";
    case TrackState::TempLost:
        return "predicting";
    default:
        return "lost";
    }
}

// 画面配色：绿检出 / 深绿滤波后 / 红击打位置
inline const cv::Scalar color_detected(0, 255, 0);
inline const cv::Scalar color_rejected(0, 165, 255);
inline const cv::Scalar color_tracked(0, 128, 0);
inline const cv::Scalar color_hit(0, 0, 255);

// 辅助图元：板面法线 / 估计圆周 / 圆心 / 上屏文字
inline const cv::Scalar color_normal(255, 0, 255);
inline const cv::Scalar color_ring(255, 128, 0);
inline const cv::Scalar color_center(255, 255, 255);
inline const cv::Scalar color_text(0, 255, 255);

// 按角点顺序连成闭合四边形
inline void draw_quad(cv::Mat &img, const std::array<cv::Point2f, 4> &corners,
                      const cv::Scalar &color)
{
    for (size_t i = 0; i < 4; ++i)
        cv::line(img, corners[i], corners[(i + 1) % 4], color, 2);
}

} // namespace vision
