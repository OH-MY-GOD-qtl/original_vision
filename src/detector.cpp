#include "detector.hpp"
#include "angle.hpp"
#include "yolo.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

// 灯条长轴的两个端点，按 y 分出上下
void endpoints(const cv::RotatedRect &bar, cv::Point2f &top, cv::Point2f &bottom)
{
    cv::Point2f p[4];
    bar.points(p);

    const bool long_is_01 = cv::norm(p[1] - p[0]) > cv::norm(p[2] - p[1]); // 长边是 p0p1 还是 p1p2
    const cv::Point2f e1 = long_is_01 ? (p[0] + p[3]) * 0.5f : (p[0] + p[1]) * 0.5f;
    const cv::Point2f e2 = long_is_01 ? (p[1] + p[2]) * 0.5f : (p[2] + p[3]) * 0.5f;

    top = e1.y < e2.y ? e1 : e2;
    bottom = e1.y < e2.y ? e2 : e1;
}

// 灯条长度取长边，与 OpenCV 的 width/height 约定无关
double length_side(const cv::RotatedRect &bar)
{
    return std::max(bar.size.width, bar.size.height);
}

// 灯条短边，与 OpenCV 的 width/height 约定无关
double short_side(const cv::RotatedRect &bar)
{
    return std::min(bar.size.width, bar.size.height);
}

// 灯条倾角：长轴相对竖直方向，顺时针为正，范围 (-90, 90)
double tilt(const cv::RotatedRect &bar)
{
    cv::Point2f top, bottom;
    endpoints(bar, top, bottom);
    return std::atan2(bottom.x - top.x, bottom.y - top.y) * vision::rad2deg;
}

// 四角：左上 → 右上 → 右下 → 左下
vision::Armor make_armor(
    const cv::Point2f &left_top, const cv::Point2f &right_top, const cv::Point2f &right_bottom,
    const cv::Point2f &left_bottom)
{
    vision::Armor armor;
    armor.corners = {left_top, right_top, right_bottom, left_bottom};
    return armor;
}

// 从总配置读出一套检测参数
vision::DetectorParams load_detector_params(const YAML::Node &yaml)
{
    vision::DetectorParams params;
    params.is_red = yaml["enemy_color"].as<std::string>() == "red";
    params.color_threshold = yaml["color_threshold"].as<double>();
    params.brightness_threshold = yaml["brightness_threshold"].as<double>();
    params.morph_size = yaml["morph_size"].as<int>();
    params.min_lightbar_ratio = yaml["min_lightbar_ratio"].as<double>();
    params.min_lightbar_area = yaml["min_lightbar_area"].as<double>();
    params.min_height_ratio = yaml["min_height_ratio"].as<double>();
    params.max_tilt_diff_deg = yaml["max_tilt_diff_deg"].as<double>();
    params.max_center_offset = yaml["max_center_offset"].as<double>();
    params.min_armor_ratio = yaml["min_armor_ratio"].as<double>();
    params.max_armor_ratio = yaml["max_armor_ratio"].as<double>();
    params.refine_radius_px = yaml["refine_radius_px"].as<int>();
    params.refine_min_contrast = yaml["refine_min_contrast"].as<double>();
    return params;
}

} // namespace

namespace vision
{

Detector::Detector(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);  // 缺少配置项或类型错误会抛异常
    cv::setNumThreads(yaml["opencv_threads"].as<int>()); // 全局设置，OpenCV 多线程只有检测在吃
    set_params(load_detector_params(yaml));

    if (yaml["detector"].as<std::string>() == "model")
        yolo_ = std::make_unique<Yolo>(config_path);
}

Detector::~Detector() = default;

void Detector::set_params(const DetectorParams &params)
{
    if (params.refine_radius_px < 0 ||
        !(params.refine_min_contrast >= 0 && params.refine_min_contrast <= 255))
        throw std::invalid_argument("灯条精修半径不能为负，灰度差范围为 0~255");
    params_ = params;
    kernel_ =
        cv::Mat::ones(params_.morph_size, params_.morph_size, CV_8U); // 方形核，点阵屏缝隙各向分布
}

// 生产路径：全程只写内部缓冲，一次复制都不做
std::vector<Armor> Detector::detect(const cv::Mat &img)
{
    if (yolo_)
        return yolo_->detect(img);
    const auto bars = find_lightbars(close_into(mask_into(img)));
    return pair(bars, gray_);
}

cv::Mat Detector::lightbar_mask(const cv::Mat &img) const
{
    return mask_into(img).clone(); // 对外给副本，调用方可以跨帧留着
}

cv::Mat Detector::close(const cv::Mat &mask) const
{
    return close_into(mask).clone(); // 同上
}

const cv::Mat &Detector::close_into(const cv::Mat &mask) const
{
    cv::morphologyEx(mask, closed_, cv::MORPH_CLOSE, kernel_); // 点阵屏断开，闭运算连成一片且不撑大外框
    return closed_;
}

// 灯条像素：敌方通道够色，且灰度也够亮
const cv::Mat &Detector::mask_into(const cv::Mat &img) const
{
    cv::split(img, channels_); // 三通道拆开，输出写进已分配的内存

    const cv::Mat &enemy = params_.is_red ? channels_[2] : channels_[0]; // 敌方通道
    const cv::Mat &other = params_.is_red ? channels_[0] : channels_[2];
    cv::subtract(enemy, other, diff_); // 饱和减，等价于 enemy - other

    cv::threshold(diff_, color_mask_, params_.color_threshold, 255, cv::THRESH_BINARY);

    cv::cvtColor(img, gray_, cv::COLOR_BGR2GRAY);
    cv::threshold(gray_, bright_mask_, params_.brightness_threshold, 255, cv::THRESH_BINARY);

    cv::bitwise_and(color_mask_, bright_mask_, mask_);
    return mask_;
}

// 灯条：轮廓的最小外接旋转矩形，去掉太小和不够细长的
std::vector<cv::RotatedRect> Detector::find_lightbars(const cv::Mat &mask) const
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::RotatedRect> bars;
    for (const auto &contour : contours)
    {
        const cv::RotatedRect bar = cv::minAreaRect(contour);
        if (bar.size.width * bar.size.height < params_.min_lightbar_area)
            continue; // 面积太小，多半是噪点
        if (length_side(bar) < short_side(bar) * params_.min_lightbar_ratio)
            continue; // 不够细长
        bars.push_back(bar);
    }
    return bars;
}

// 左右配对：先算出所有过筛的候选，再按一致性贪心认领，一根灯条只用一次
std::vector<Armor> Detector::pair(const std::vector<cv::RotatedRect> &bars, const cv::Mat &gray) const
{
    CV_Assert(gray.empty() || gray.type() == CV_8UC1);
    struct Candidate
    {
        double score; // 三个一致性偏差之和，越小越像同一块板
        size_t left;
        size_t right;
    };
    std::vector<Candidate> candidates;

    std::vector<double> tilts(bars.size());
    for (size_t i = 0; i < bars.size(); ++i)
        tilts[i] = tilt(bars[i]);

    for (size_t i = 0; i < bars.size(); ++i)
    {
        for (size_t j = i + 1; j < bars.size(); ++j)
        {
            const cv::RotatedRect &a = bars[i];
            const cv::RotatedRect &b = bars[j];

            const double h = std::min(length_side(a), length_side(b));
            if (h < std::max(length_side(a), length_side(b)) * params_.min_height_ratio)
                continue; // 高度差太大

            if (std::abs(tilts[i] - tilts[j]) > params_.max_tilt_diff_deg)
                continue; // 两灯条不平行，不是同一块装甲板

            const double dy = std::abs(a.center.y - b.center.y);
            if (dy > h * params_.max_center_offset)
                continue; // 上下没对齐

            const double gap = std::abs(a.center.x - b.center.x);
            if (gap < h * params_.min_armor_ratio || gap > h * params_.max_armor_ratio)
                continue; // 间距不像装甲板

            // 三项都过了筛，各自落在 [0,1]，加起来就是这对灯条有多不像同一块板
            const double score = (1.0 - h / std::max(length_side(a), length_side(b))) +
                                 std::abs(tilts[i] - tilts[j]) / params_.max_tilt_diff_deg +
                                 dy / (h * params_.max_center_offset);

            const bool a_is_left = a.center.x < b.center.x;
            candidates.push_back({score, a_is_left ? i : j, a_is_left ? j : i});
        }
    }

    // 贪心：越齐的先认领，一根灯条只属于一块板
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &x, const Candidate &y) { return x.score < y.score; });

    std::vector<bool> used(bars.size(), false);
    std::vector<Armor> armors;
    for (const Candidate &c : candidates)
    {
        if (used[c.left] || used[c.right])
            continue; // 这两根灯条已经配给更齐的板了
        used[c.left] = true;
        used[c.right] = true;

        cv::Point2f left_top, left_bottom, right_top, right_bottom;
        endpoints(bars[c.left], left_top, left_bottom);
        endpoints(bars[c.right], right_top, right_bottom);
        auto armor = make_armor(left_top, right_top, right_bottom, left_bottom);
        auto refined = armor.corners;
        if (params_.refine_radius_px > 0 && !gray.empty() &&
            refine_bar(gray, bars[c.left], refined[0], refined[3]) &&
            refine_bar(gray, bars[c.right], refined[1], refined[2]) && valid_corners(refined))
            armor.corners = refined; // 单侧失败时两侧都用粗角点
        armors.push_back(armor);
    }
    return armors;
}

} // namespace vision
