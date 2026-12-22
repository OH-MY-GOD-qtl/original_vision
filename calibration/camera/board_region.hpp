#pragma once

#include <filesystem>
#include <fstream>
#include <string>

#include <opencv2/core.hpp>

namespace calibration
{

// 只给框选过的照片附加 .roi 文件，四个整数依次为原图像素 x、y、宽、高。
inline bool save_region(const std::string &path, cv::Rect roi)
{
    if (roi.empty())
        return true;
    std::ofstream out(path + ".roi");
    out << roi.x << ' ' << roi.y << ' ' << roi.width << ' ' << roi.height << '\n';
    out.close();
    return out.good();
}

inline bool load_region(const std::string &path, cv::Size size, cv::Rect &roi)
{
    roi = {};
    if (!std::filesystem::exists(path + ".roi"))
        return true;
    std::ifstream in(path + ".roi");
    if (!(in >> roi.x >> roi.y >> roi.width >> roi.height))
        return false;
    in >> std::ws;
    return in.eof() && !roi.empty() && roi.x >= 0 && roi.y >= 0 &&
           roi.width <= size.width - roi.x && roi.height <= size.height - roi.y;
}

} // namespace calibration
