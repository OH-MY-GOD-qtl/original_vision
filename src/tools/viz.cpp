#include "tools/viz.hpp"

#include <cmath>

#include <opencv2/imgproc.hpp>

#include "command.hpp"
#include "target.hpp"

namespace vision
{

bool has_aim_marker(const Command &command)
{
    return command.control && !command.is_empty && command.distance > 0 &&
           std::isfinite(command.distance) && std::isfinite(command.yaw) &&
           std::isfinite(command.pitch) && std::isfinite(command.armor_yaw);
}

const char *track_label(TrackState state)
{
    switch (state)
    {
    case TrackState::Detecting:
        return "detecting";
    case TrackState::Tracking:
        return "tracking";
    case TrackState::TempLost:
        return "predicting";
    default:
        return "lost";
    }
}

void draw_quad(cv::Mat &img, const std::array<cv::Point2f, 4> &corners, const cv::Scalar &color)
{
    for (size_t i = 0; i < 4; ++i)
        cv::line(img, corners[i], corners[(i + 1) % 4], color, 2);
}

} // namespace vision
