#pragma once

#include <chrono>
#include <future>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace calibration
{

enum class DetectionMode
{
    Preview,
    Sample
};

// SB 直接返回亚像素角点。
inline std::vector<cv::Point2f> detect_sb(const cv::Mat &image, cv::Size pattern,
                                          DetectionMode mode)
{
    cv::Mat gray;
    if (image.channels() == 1)
        gray = image;
    else
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point2f> corners;
    int flags = cv::CALIB_CB_NORMALIZE_IMAGE;
    if (mode == DetectionMode::Sample)
        flags |= cv::CALIB_CB_ACCURACY;
    if (cv::findChessboardCornersSB(gray, pattern, corners, flags))
        return corners;
    if (mode == DetectionMode::Sample &&
        cv::findChessboardCornersSB(gray, pattern, corners, flags | cv::CALIB_CB_EXHAUSTIVE))
        return corners;
    return {};
}

// 空框表示全图。内参标定和手眼解算始终使用原图像素坐标。
inline std::vector<cv::Point2f> find_corners(const cv::Mat &image, cv::Size pattern,
                                             cv::Rect roi = {})
{
    const cv::Rect bounds({}, image.size());
    if (image.empty() || (roi != cv::Rect{} && (roi.empty() || (roi & bounds) != roi)))
        return {};
    if (roi.empty())
        roi = bounds;
    auto corners = detect_sb(image(roi), pattern, DetectionMode::Sample);
    for (auto &point : corners)
        point += cv::Point2f(roi.tl());
    return corners;
}

inline constexpr double preview_scale = 0.5;

inline std::vector<cv::Point2f> preview_corners(const cv::Mat &small, cv::Size pattern,
                                                cv::Point origin)
{
    auto corners = detect_sb(small, pattern, DetectionMode::Preview);
    // 缩放以像素中心为基准，先还原到框内坐标，再加原图偏移。
    constexpr float factor = 1.0 / preview_scale;
    constexpr float offset = (factor - 1) / 2;
    for (auto &point : corners)
        point = point * factor + cv::Point2f(offset, offset) + cv::Point2f(origin);
    return corners;
}

// 鼠标框选不暂停读图和串口。后台只持有缩略图，切换区域时丢弃旧框结果。
class ChessboardPreview
{
  public:
    ChessboardPreview(cv::Size pattern, const std::string &window)
        : pattern_(pattern), window_(window)
    {
        cv::setMouseCallback(window_, mouse, this);
    }

    ~ChessboardPreview() { cv::setMouseCallback(window_, nullptr); }

    cv::Rect roi() const { return roi_; }
    bool selecting() const { return dragging_; }

    bool draw(cv::Mat &view)
    {
        using namespace std::chrono_literals;
        if (size_ != view.size())
        {
            size_ = view.size();
            reset({});
        }
        const auto now = Clock::now();
        if (pending_.valid() && pending_.wait_for(0ms) == std::future_status::ready)
        {
            auto result = pending_.get();
            if (accept_pending_)
            {
                corners_ = std::move(result);
                stamp_ = submitted_;
            }
        }
        if (!pending_.valid() && !dragging_)
        {
            const auto area = roi_.empty() ? cv::Rect({}, size_) : roi_;
            cv::Mat small;
            cv::resize(view(area), small, {}, preview_scale, preview_scale, cv::INTER_AREA);
            submitted_ = now;
            accept_pending_ = true;
            pending_ = std::async(std::launch::async, preview_corners, small, pattern_, area.tl());
        }
        const auto box = dragging_ ? cv::Rect(start_, end_) : roi_;
        if (!box.empty())
            cv::rectangle(view, box, {0, 220, 255}, 2);
        if (dragging_ || corners_.empty() || now - stamp_ >= 200ms)
            return false;
        cv::drawChessboardCorners(view, pattern_, corners_, true);
        return true;
    }

  private:
    using Clock = std::chrono::steady_clock;
    cv::Size pattern_, size_;
    std::string window_;
    cv::Rect roi_;
    cv::Point start_, end_;
    bool dragging_ = false;
    bool accept_pending_ = false;
    Clock::time_point submitted_{}, stamp_{};
    std::future<std::vector<cv::Point2f>> pending_;
    std::vector<cv::Point2f> corners_;

    void reset(cv::Rect box)
    {
        roi_ = box;
        dragging_ = accept_pending_ = false;
        corners_.clear();
    }

    static void mouse(int event, int x, int y, int, void *data)
    {
        auto &self = *static_cast<ChessboardPreview *>(data);
        if (event == cv::EVENT_RBUTTONDOWN)
            self.reset({});
        else if (event == cv::EVENT_LBUTTONDOWN)
        {
            self.start_ = self.end_ = {x, y};
            self.dragging_ = true;
        }
        else if (self.dragging_)
        {
            self.end_ = {x, y};
            if (event != cv::EVENT_LBUTTONUP)
                return;
            const auto box = cv::Rect(self.start_, self.end_) & cv::Rect({}, self.size_);
            self.dragging_ = false;
            if (box.width >= 32 && box.height >= 32)
                self.reset(box);
        }
    }
};

} // namespace calibration
