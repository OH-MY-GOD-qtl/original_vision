#include "estimation/adaptive.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vision::estimation
{

AdaptiveNoise::AdaptiveNoise(double tau_s, double max_scale) : tau_s_(tau_s), max_scale_(max_scale)
{
    if (!(tau_s > 0 && std::isfinite(tau_s)))
        throw std::invalid_argument("自适应时间常数必须为有限正数");
    if (!(max_scale >= 1 && std::isfinite(max_scale)))
        throw std::invalid_argument("过程噪声倍率上限必须有限且不得小于 1");
}

void AdaptiveNoise::update(double dt, double nis_sum, int accepted, int dimensions)
{
    if (dimensions < 1)
        throw std::invalid_argument("观测维数必须为正");
    // 未接受观测时向基准倍率回落。
    const double mean = accepted > 0 ? nis_sum / accepted : 0.0;
    const double desired = std::clamp(mean / dimensions, 1.0, max_scale_);
    scale += -std::expm1(-dt / tau_s_) * (desired - scale);
}

} // namespace vision::estimation
