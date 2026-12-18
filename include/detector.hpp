#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "armor.hpp"

namespace vision
{

class Yolo; // 网络检测，只在 detector.cpp 里建

// 检测参数：Detector 与调参工具共用这一份定义，避免两边各写一套
struct DetectorParams
{
    bool is_red;               // 敌方颜色，true 红 false 蓝
    double color_threshold;    // 敌方通道减去对方通道的阈值
    double brightness_threshold; // 灰度阈值
    int morph_size;            // 闭运算核边长，像素，1 表示不处理
    double min_lightbar_area;  // 灯条面积下限，像素²
    double min_lightbar_ratio; // 灯条高/宽 下限
    double min_height_ratio;   // 两灯条高度 短/长 下限
    double max_tilt_diff_deg;  // 两灯条倾角差 上限，度
    double max_center_offset;  // 中心上下偏移/灯条高 上限
    double min_armor_ratio;    // 两灯条间距/灯条高 下限
    double max_armor_ratio;    // 两灯条间距/灯条高 上限
    int refine_radius_px;      // 原始灰度图上的边缘搜索半径，0 关闭
    double refine_min_contrast; // 边缘内外灰度差下限
};

// 检测：图像 → 装甲板像素角点，不做坐标解算
class Detector
{
  public:
    explicit Detector(const std::string &config_path);
    ~Detector();

    const DetectorParams &params() const { return params_; } // 调参工具拿来起步
    void set_params(const DetectorParams &params);            // 调参工具热更新用

    std::vector<Armor> detect(const cv::Mat &img); // 非 const：推理会写内部缓冲

    // 拆开的四步，调参工具要单独看中间结果；返回的是副本，可以跨帧留着
    cv::Mat lightbar_mask(const cv::Mat &img) const;                         // 颜色 + 亮度 → 二值图
    cv::Mat close(const cv::Mat &mask) const;                                // 闭运算，点阵屏连成一片
    std::vector<cv::RotatedRect> find_lightbars(const cv::Mat &mask) const;  // 连通域 → 旋转矩形
    // 传入同帧灰度图时，配对后精修两条灯条。仅传几何数据时保留粗角点
    std::vector<Armor> pair(const std::vector<cv::RotatedRect> &bars,
                            const cv::Mat &gray = {}) const;

  private:
    // 真正干活的版本，结果写进下面那几个缓冲，返回引用；只在类内部用，不得拿出去留存
    const cv::Mat &mask_into(const cv::Mat &img) const;
    const cv::Mat &close_into(const cv::Mat &mask) const;

    bool refine_bar(const cv::Mat &gray, const cv::RotatedRect &bar,
                    cv::Point2f &top, cv::Point2f &bottom) const;

    DetectorParams params_;
    cv::Mat kernel_; // 形态学核，由 morph_size 构造

    // 每帧的中间量，复用同一块内存，避免每帧新建 8 个 1.5MB 的 Mat
    mutable std::vector<cv::Mat> channels_{3}; // split 的三通道

    mutable cv::Mat diff_;        // 敌方通道减对方通道
    mutable cv::Mat color_mask_;  // 色差过阈值
    mutable cv::Mat gray_;        // 转灰度
    mutable cv::Mat bright_mask_; // 灰度过阈值
    mutable cv::Mat mask_;        // 色差与亮度取与，得到灯条像素
    mutable cv::Mat closed_;      // 闭运算结果

    std::unique_ptr<Yolo> yolo_; // 非空表示走网络，传统那套不用
};

} // namespace vision
