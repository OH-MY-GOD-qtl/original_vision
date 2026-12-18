#include "detector.hpp"

#include <algorithm>
#include <cmath>

namespace
{

// 沿任意方向做双线性采样。越界直接放弃，避免边界复制产生假边缘
bool sample(const cv::Mat &gray, cv::Point2f p, float &value)
{
    if (!(p.x >= 0 && p.y >= 0 && p.x < gray.cols - 1 && p.y < gray.rows - 1))
        return false;
    const int x = static_cast<int>(p.x);
    const int y = static_cast<int>(p.y);
    const float dx = p.x - x;
    const float dy = p.y - y;
    const auto *a = gray.ptr<uchar>(y) + x;
    const auto *b = gray.ptr<uchar>(y + 1) + x;
    value = (1 - dy) * ((1 - dx) * a[0] + dx * a[1]) + dy * ((1 - dx) * b[0] + dx * b[1]);
    return true;
}

// 从亮区向外找半高点。在局部灰度上插值，多个交点表示附近有干扰
bool edge(const cv::Mat &gray, const vision::DetectorParams &params, cv::Point2f origin,
          cv::Point2f outward, float half_size, cv::Point2f &point)
{
    const int radius = params.refine_radius_px;
    const float start = -std::min(float(radius), half_size);
    float inside, outside;
    if (!sample(gray, origin + start * outward, inside) ||
        !sample(gray, origin + float(radius) * outward, outside) ||
        inside - outside < params.refine_min_contrast)
        return false;

    const float level = (inside + outside) * 0.5f;
    float previous = inside;
    float distance = start;
    bool found = false;
    for (int i = int(std::floor(start)) + 1; i <= radius; ++i)
    {
        float current;
        if (!sample(gray, origin + float(i) * outward, current))
            return false;
        if (previous > level && current <= level)
        {
            if (found)
                return false;
            const float fraction = (previous - level) / (previous - current);
            point = origin + (distance + fraction * (i - distance)) * outward;
            found = true;
        }
        previous = current;
        distance = float(i);
    }
    return found;
}

} // namespace

namespace vision
{

// 三个截面的中点拟合中轴，再沿中轴精修上下端点。只处理配对成功的灯条
bool Detector::refine_bar(const cv::Mat &gray, const cv::RotatedRect &bar, cv::Point2f &top,
                          cv::Point2f &bottom) const
{
    const float length = float(cv::norm(bottom - top));
    const float width = std::min(bar.size.width, bar.size.height);
    if (length <= 2.0f * params_.refine_radius_px || width <= 0)
        return false;

    const cv::Point2f axis = (bottom - top) / length;
    const cv::Point2f left_normal(-axis.y, axis.x); // 图像 y 向下，灯条中轴从上指向下
    cv::Point2f centers[3];
    for (int i = 0; i < 3; ++i)
    {
        const auto mid = bar.center + ((i - 1) * 0.25f * length) * axis;
        const auto half = width * 0.5f * left_normal;
        cv::Point2f right, left;
        if (!edge(gray, params_, mid - half, -left_normal, width / 2, right) ||
            !edge(gray, params_, mid + half, left_normal, width / 2, left))
            return false;
        centers[i] = (right + left) * 0.5f;
    }

    const auto center = (centers[0] + centers[1] + centers[2]) / 3.0f;
    const auto direction = centers[2] - centers[0];
    const float span = float(cv::norm(direction));
    if (!(span > 0))
        return false;
    const auto fitted = direction / span;
    const auto half = (length * 0.5f) * fitted;
    cv::Point2f a, b;
    if (!edge(gray, params_, center - half, -fitted, length / 2, a) ||
        !edge(gray, params_, center + half, fitted, length / 2, b))
        return false;
    if (a.y >= b.y || cv::norm(a - top) > params_.refine_radius_px ||
        cv::norm(b - bottom) > params_.refine_radius_px)
        return false;
    top = a;
    bottom = b;
    return true;
}

} // namespace vision
