#pragma once

#include <chrono>
#include <future>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace calibration
{

constexpr int board_flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;

// 保存与手眼采样都重新检测按键时的原图，不能复用预览角点。
inline std::vector<cv::Point2f> find_corners(const cv::Mat &image, cv::Size pattern,
                                             bool refine = false)
{
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> corners;
    if (!cv::findChessboardCorners(gray, pattern, corners, board_flags))
        return {};
    if (refine)
        cv::cornerSubPix(
            gray, corners, {11, 11}, {-1, -1},
            cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.001));
    return corners;
}

// 只提供预览提示。至多一个任务，检测忙时跳帧，丢弃超过 100 ms 的提示。
class ChessboardPreview
{
  public:
    explicit ChessboardPreview(cv::Size pattern) : pattern_(pattern) {}

    bool draw(cv::Mat &view)
    {
        using namespace std::chrono_literals;
        const auto now = Clock::now();
        if (pending_.valid() && pending_.wait_for(0ms) == std::future_status::ready)
        {
            corners_ = pending_.get();
            stamp_ = submitted_;
        }
        if (!pending_.valid())
        {
            cv::Mat small;
            cv::resize(view, small, {}, 0.5, 0.5, cv::INTER_AREA);
            submitted_ = now;
            pending_ = std::async(std::launch::async, detect, small, pattern_);
        }
        if (corners_.empty() || now - stamp_ >= 100ms)
            return false;
        cv::drawChessboardCorners(view, pattern_, corners_, true);
        return true;
    }

  private:
    using Clock = std::chrono::steady_clock;
    cv::Size pattern_;
    Clock::time_point submitted_{}, stamp_{};
    std::future<std::vector<cv::Point2f>> pending_;
    std::vector<cv::Point2f> corners_;

    static std::vector<cv::Point2f> detect(const cv::Mat &small, cv::Size pattern)
    {
        cv::Mat gray;
        cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> corners;
        if (!cv::checkChessboard(gray, pattern) ||
            !cv::findChessboardCorners(gray, pattern, corners,
                                       board_flags | cv::CALIB_CB_FAST_CHECK))
            return {};
        for (auto &point : corners)
            point = point * 2 + cv::Point2f(0.5f, 0.5f);
        return corners;
    }
};

} // namespace calibration
