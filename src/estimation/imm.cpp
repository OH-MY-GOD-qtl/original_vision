#include "estimation/imm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "angle.hpp"

namespace vision::estimation
{
using motion::Estimate;

namespace
{
// 两个分量按矩匹配融合。必须计入模型均值之差，否则会低估切换时的不确定度。
Estimate mix(const Estimate &cv, const Estimate &ca, double weight)
{
    Estimate out;
    motion::State dx = ca.x - cv.x;
    dx(motion::Theta) = std::remainder(dx(motion::Theta), 2 * pi);
    const Eigen::Vector4d da = ca.acceleration - cv.acceleration;
    const double between = weight * (1 - weight);
    out.x = cv.x + weight * dx;
    out.acceleration = cv.acceleration + weight * da;
    out.P = (1 - weight) * cv.P + weight * ca.P + between * dx * dx.transpose();
    out.cross = (1 - weight) * cv.cross + weight * ca.cross + between * dx * da.transpose();
    out.variance = (1 - weight) * cv.variance + weight * ca.variance +
                   between * da * da.transpose();
    return out;
}
} // namespace

Imm::Imm(double cv_to_ca, double ca_to_cv) : cv_to_ca_(cv_to_ca), ca_to_cv_(ca_to_cv)
{
    if (!(cv_to_ca > 0 && ca_to_cv > 0 && std::isfinite(cv_to_ca + ca_to_cv)))
        throw std::invalid_argument("IMM 转移率必须为正且总和有限");
}

void Imm::reset(const Estimate &initial)
{
    ca_weight = cv_to_ca_ / (cv_to_ca_ + ca_to_cv_);
    cv = ca = initial;
    // CV 不估计加速度，只有 CA 继承建轨时的加速度方差。
    cv.variance.setZero();
}

void Imm::interact(double dt)
{
    // 连续时间双状态转移率，避免帧率变化时改变模型平均驻留时间。
    const double rate = cv_to_ca_ + ca_to_cv_;
    const double transition = -std::expm1(-dt * rate) / rate;
    const double to_ca = cv_to_ca_ * transition;
    const double to_cv = ca_to_cv_ * transition;
    const double prior_ca = (1 - ca_weight) * to_ca + ca_weight * (1 - to_cv);
    const double prior_cv = (1 - ca_weight) * (1 - to_ca) + ca_weight * to_cv;
    const auto next_cv = mix(cv, ca, ca_weight * to_cv / prior_cv);
    const auto next_ca = mix(cv, ca, ca_weight * (1 - to_cv) / prior_ca);
    cv = next_cv;
    ca = next_ca;
    ca_weight = prior_ca;
}

bool Imm::reweight(double log_cv, double log_ca)
{
    const double peak = std::max(log_cv, log_ca);
    const double ca_prob = ca_weight * std::exp(log_ca - peak);
    const double cv_prob = (1 - ca_weight) * std::exp(log_cv - peak);
    if (!(ca_prob + cv_prob > 0))
        return false;
    ca_weight = ca_prob / (ca_prob + cv_prob);
    return true;
}

Estimate Imm::fused() const
{
    return mix(cv, ca, ca_weight);
}

} // namespace vision::estimation
