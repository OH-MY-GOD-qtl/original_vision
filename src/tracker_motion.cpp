#include "tracker.hpp"

#include <algorithm>
#include <cmath>

namespace vision
{

void Tracker::start_motion()
{
    ca_weight_ = model_ == Model::CA ? 1.0 : 0.0;
    if (model_ != Model::CA && model_ != Model::IMM)
        return;

    // 加速度初始方差对应一秒的 CV 过程噪声。
    estimate_.variance.diagonal() << process_noise_, process_noise_, process_noise_, rotation_noise_;
    if (model_ == Model::IMM)
    {
        ca_weight_ = cv_to_ca_ / (cv_to_ca_ + ca_to_cv_);
        cv_ = ca_ = estimate_;
        cv_.variance.setZero();
        estimate_ = mix(cv_, ca_, ca_weight_);
    }
}

// 两个分量按矩匹配融合。必须计入模型均值之差，否则会低估切换时的不确定度。
Tracker::Estimate Tracker::mix(const Estimate &cv, const Estimate &ca, double weight)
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

void Tracker::predict(double dt)
{
    if (model_ == Model::CA)
        return motion::predict_ca(estimate_, dt, jerk_noise_, angular_jerk_noise_);
    const double linear_noise = process_noise_ * noise_scale_;
    const double angular_noise = rotation_noise_ * noise_scale_;
    if (model_ != Model::IMM)
        return motion::predict_cv(estimate_, dt, linear_noise, angular_noise);

    // 连续时间双状态转移率，避免帧率变化时改变模型平均驻留时间。
    const double rate = cv_to_ca_ + ca_to_cv_;
    const double transition = -std::expm1(-dt * rate) / rate;
    const double to_ca = cv_to_ca_ * transition;
    const double to_cv = ca_to_cv_ * transition;
    const double prior_ca = (1 - ca_weight_) * to_ca + ca_weight_ * (1 - to_cv);
    const double prior_cv = (1 - ca_weight_) * (1 - to_ca) + ca_weight_ * to_cv;
    auto next_cv = mix(cv_, ca_, ca_weight_ * to_cv / prior_cv);
    auto next_ca = mix(cv_, ca_, ca_weight_ * (1 - to_cv) / prior_ca);
    motion::predict_cv(next_cv, dt, linear_noise, angular_noise);
    motion::predict_ca(next_ca, dt, jerk_noise_, angular_jerk_noise_);
    cv_ = next_cv;
    ca_ = next_ca;
    ca_weight_ = prior_ca;
    estimate_ = mix(cv_, ca_, ca_weight_);
}

bool Tracker::update(const ArmorPose &armor, int i)
{
    double log_cv, log_ca;
    if (model_ != Model::IMM)
        return correct(estimate_, armor, i, log_cv);

    // 同一检测、同一板号更新两支。任一更新越过几何边界时整次回滚。
    auto next_cv = cv_, next_ca = ca_;
    if (!correct(next_cv, armor, i, log_cv) || !correct(next_ca, armor, i, log_ca))
        return false;
    const double peak = std::max(log_cv, log_ca);
    const double ca = ca_weight_ * std::exp(log_ca - peak);
    const double cv = (1 - ca_weight_) * std::exp(log_cv - peak);
    if (!(ca + cv > 0))
        return false;
    ca_weight_ = ca / (ca + cv);
    cv_ = next_cv;
    ca_ = next_ca;
    estimate_ = mix(cv_, ca_, ca_weight_);
    return true;
}

} // namespace vision
