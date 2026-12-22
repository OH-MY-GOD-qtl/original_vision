// 标定回归：合成暗光棋盘，检查框选范围读写、越界拒绝和原图角点坐标。
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "board_region.hpp"
#include "chessboard.hpp"

namespace
{
struct TemporaryRegion
{
    const std::string path = cv::tempfile(".jpg");

    ~TemporaryRegion()
    {
        std::error_code error;
        std::filesystem::remove(path + ".roi", error);
    }
};
} // namespace

int main()
try
{
    const cv::Size pattern(11, 8);
    constexpr int white_gray = 60;
    constexpr int black_gray = 8;
    constexpr int cell = 32;
    const cv::Rect roi(117, 63, (pattern.width + 3) * cell, (pattern.height + 3) * cell);
    cv::Mat image(roi.height + 150, roi.width + 200, CV_8UC3);
    cv::RNG rng(42);
    rng.fill(image, cv::RNG::UNIFORM, 0, 255);
    image(roi).setTo(cv::Scalar::all(white_gray));
    for (int row = 0; row <= pattern.height; ++row)
        for (int col = 0; col <= pattern.width; ++col)
            if ((row + col) % 2 == 0)
                image(cv::Rect(roi.x + (col + 1) * cell, roi.y + (row + 1) * cell, cell, cell))
                    .setTo(cv::Scalar::all(black_gray));

    const TemporaryRegion region;
    const auto &path = region.path;
    cv::Rect loaded;
    if (!calibration::load_region(path, image.size(), loaded) || !loaded.empty() ||
        !calibration::save_region(path, roi) ||
        !calibration::load_region(path, image.size(), loaded) || loaded != roi ||
        calibration::load_region(path, roi.size(), loaded))
        throw std::runtime_error("ROI persistence or bounds check failed");
    if (!(std::ofstream(path + ".roi") << "1 2 32 32oops"))
        throw std::runtime_error("failed to write malformed ROI");
    if (calibration::load_region(path, image.size(), loaded))
        throw std::runtime_error("malformed ROI accepted");

    cv::Mat gray, small;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    const auto scale = calibration::preview_scale;
    cv::resize(image(roi), small, {}, scale, scale, cv::INTER_AREA);
    const auto preview = calibration::preview_corners(small, pattern, roi.tl());
    if (int(preview.size()) != pattern.area())
        throw std::runtime_error("preview missed board");
    const auto corners = calibration::find_corners(image, pattern, roi);
    const auto offline = calibration::find_corners(gray, pattern, roi);
    if (int(corners.size()) != pattern.area() || offline.size() != corners.size())
        throw std::runtime_error("missing corners");
    const auto check_coordinates = [&](cv::Point2f p)
    {
        const double col = std::round((p.x - roi.x + 0.5) / cell);
        const double row = std::round((p.y - roi.y + 0.5) / cell);
        const cv::Point2f expected(roi.x + col * cell - 0.5, roi.y + row * cell - 0.5);
        if (col < 2 || col > pattern.width + 1 || row < 2 || row > pattern.height + 1 ||
            cv::norm(p - expected) > 0.5)
            throw std::runtime_error("incorrect full-image coordinates");
    };
    for (size_t i = 0; i < corners.size(); ++i)
    {
        check_coordinates(preview[i]);
        check_coordinates(corners[i]);
        if (cv::norm(offline[i] - corners[i]) > 0.5)
            throw std::runtime_error("offline corners differ from sample");
    }
    if (!calibration::find_corners(gray, pattern, {0, 0, 96, 96}).empty())
        throw std::runtime_error("found a board outside the selected area");
}
catch (const std::exception &error)
{
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
