#pragma once

#include <array>

#include <opencv2/imgproc.hpp>

namespace vision
{

// 画面配色：绿检出 / 深绿滤波后 / 红击打位置
inline const cv::Scalar color_detected(0, 255, 0);
inline const cv::Scalar color_tracked(0, 128, 0);
inline const cv::Scalar color_hit(0, 0, 255);

// 辅助图元：板面法线 / 估计圆周 / 圆心 / 上屏文字 / 板面三轴（模型 x y z）
inline const cv::Scalar color_normal(255, 0, 255);
inline const cv::Scalar color_ring(255, 128, 0);
inline const cv::Scalar color_center(255, 255, 255);
inline const cv::Scalar color_text(0, 255, 255);
inline const std::array<cv::Scalar, 3> color_axis = {cv::Scalar(255, 255, 0),
                                                     cv::Scalar(255, 0, 255),
                                                     cv::Scalar(0, 128, 255)};

// 按角点顺序连成闭合四边形
inline void draw_quad(cv::Mat &img, const std::array<cv::Point2f, 4> &corners,
                      const cv::Scalar &color)
{
    for (size_t i = 0; i < 4; ++i)
        cv::line(img, corners[i], corners[(i + 1) % 4], color, 2);
}

} // namespace vision
