#pragma once

#include <array>
#include <cmath>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace vision
{

// 装甲板：Detector 填像素角点，Solver 填世界系坐标与板面角度
struct Armor
{
    std::array<cv::Point2f, 4> corners;            // 像素角点，左上→右上→右下→左下，取灯条中轴线端点
    int unit = 0;                                  // 兵种标记；传统检测恒为 0，网络填类别序号（0 起）
    bool alive = true;                             // 是否存活；传统检测恒为 true
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero(); // 世界系坐标，solved 为 true 时有效
    double yaw = 0.0;                              // 板面法线的世界系偏航角，rad，正为向右
    double pitch = 0.0;                           // 板面朝外法线的世界系仰角，rad，正为向上
    double roll = 0.0;                            // 绕板面向内法线的自转，rad，正面看顺时针为正
    bool solved = false;                          // Solver 解算成功才置 true
    Eigen::Matrix4d covariance = Eigen::Matrix4d::Zero(); // 世界系 [x,y,z,yaw] 测量协方差，m、rad
};

// 图像 y 向下，左上起顺时针。叉积同时排除重合、共线、自交和反序
inline bool valid_corners(const std::array<cv::Point2f, 4> &points)
{
    for (size_t i = 0; i < points.size(); ++i)
    {
        const auto a = points[(i + 1) % 4] - points[i];
        const auto b = points[(i + 2) % 4] - points[(i + 1) % 4];
        const double cross = a.cross(b);
        if (!std::isfinite(cross) || cross <= 0)
            return false;
    }
    const auto diagonal = points[2] - points[0];
    return diagonal.cross(points[3] - points[1]) >= 2.0; // 面积至少 1 px²
}

// 四角点求中心，像素角点和投影结果都走它
inline cv::Point2f center_of(const std::array<cv::Point2f, 4> &corners)
{
    return (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25f;
}

} // namespace vision
