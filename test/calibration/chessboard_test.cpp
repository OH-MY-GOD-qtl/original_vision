#include <cmath>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "board_region.hpp"
#include "chessboard.hpp"

int main(int, char **argv)
{
    const auto yaml = YAML::LoadFile(argv[1]);
    const cv::Size pattern(yaml["pattern_cols"].as<int>(), yaml["pattern_rows"].as<int>());
    constexpr int cell = 32;
    const cv::Rect roi(117, 63, (pattern.width + 3) * cell, (pattern.height + 3) * cell);
    cv::Mat image(roi.height + 150, roi.width + 200, CV_8UC3);
    cv::RNG rng(42);
    rng.fill(image, cv::RNG::UNIFORM, 0, 255);
    image(roi).setTo(cv::Scalar::all(60));
    for (int row = 0; row <= pattern.height; ++row)
        for (int col = 0; col <= pattern.width; ++col)
            if ((row + col) % 2 == 0)
                image(cv::Rect(roi.x + (col + 1) * cell, roi.y + (row + 1) * cell, cell, cell))
                    .setTo(cv::Scalar::all(8));

    const std::string path = cv::tempfile(".jpg");
    cv::Rect loaded;
    if (!calibration::load_region(path, image.size(), loaded) || !loaded.empty() ||
        !calibration::save_region(path, roi) ||
        !calibration::load_region(path, image.size(), loaded) || loaded != roi ||
        calibration::load_region(path, roi.size(), loaded))
        throw std::runtime_error("ROI persistence or bounds check failed");
    std::ofstream(path + ".roi") << "1 2 32 32oops";
    if (calibration::load_region(path, image.size(), loaded))
        throw std::runtime_error("malformed ROI accepted");
    std::filesystem::remove(path + ".roi");

    cv::Mat gray, small;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::resize(image(roi), small, {}, 0.5, 0.5, cv::INTER_AREA);
    if (calibration::detect_sb(small, pattern, true).empty())
        throw std::runtime_error("preview missed board");
    const auto corners = calibration::find_corners(image, pattern, roi);
    const auto offline = calibration::find_corners(gray, pattern, roi);
    if (int(corners.size()) != pattern.area() || offline.size() != corners.size())
        throw std::runtime_error("missing corners");
    for (size_t i = 0; i < corners.size(); ++i)
    {
        const auto p = corners[i];
        const double col = std::round((p.x - roi.x + 0.5) / cell);
        const double row = std::round((p.y - roi.y + 0.5) / cell);
        const cv::Point2f expected(roi.x + col * cell - 0.5, roi.y + row * cell - 0.5);
        if (col < 2 || col > pattern.width + 1 || row < 2 || row > pattern.height + 1 ||
            cv::norm(p - expected) > 0.5 || cv::norm(offline[i] - p) > 0.5)
            throw std::runtime_error("incorrect full-image coordinates");
    }
    if (!calibration::find_corners(gray, pattern, {0, 0, 96, 96}).empty())
        throw std::runtime_error("found a board outside the selected area");
}
