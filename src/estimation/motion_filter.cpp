#include "estimation/motion_filter.hpp"

#include <stdexcept>

namespace vision::estimation
{

static AxisModels models(const AxisConfig &axis)
{
    return {axis.strategy == Strategy::Fixed ? axis.model : motion::Model::CV,
            axis.strategy == Strategy::IMM, axis.transition};
}

MotionFilter::MotionFilter(AxisConfig linear, AxisConfig angular, AdaptiveNoise adaptive)
    : linear_noise_(linear.noise), angular_noise_(angular.noise),
      adaptive_enabled_(linear.strategy == Strategy::Adaptive),
      follow_(angular.strategy == Strategy::Follow), adaptive_(adaptive),
      bank_(models(linear), models(angular), follow_)
{
    if (linear.strategy == Strategy::Follow || angular.strategy == Strategy::Adaptive)
        throw std::invalid_argument("只有自转可跟随，只有平移可独立配置 Adaptive");
}

void MotionFilter::reset(const motion::Estimate &initial)
{
    adaptive_.scale = 1;
    // 启用的加速度初始方差对应一秒的 CV 过程噪声。
    bank_.reset(initial, linear_noise_.acceleration, angular_noise_.acceleration);
}

void MotionFilter::predict(double dt)
{
    const double angular_scale = follow_ ? adaptive_.scale : 1;
    bank_.predict(dt, linear_noise_, angular_noise_, adaptive_.scale, angular_scale);
}

void MotionFilter::finish_frame(double dt, double nis_sum, int accepted)
{
    if (adaptive_enabled_)
        adaptive_.update(dt, nis_sum, accepted);
}

} // namespace vision::estimation
