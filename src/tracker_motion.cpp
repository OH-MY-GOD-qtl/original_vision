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

void Tracker::predict_cv(Estimate &e, double dt) const
{
    Covariance F = Covariance::Identity();
    Covariance Q = Covariance::Zero();
    const auto advance = [&](int pos, int vel, double q)
    {
        q *= noise_scale_;
        F(pos, vel) = dt;
        Q(pos, pos) = q * dt * dt * dt / 3;
        Q(pos, vel) = Q(vel, pos) = q * dt * dt / 2;
        Q(vel, vel) = q * dt;
    };
    for (int i = 0; i < 3; ++i)
        advance(i, i + 3, process_noise_);
    advance(Theta, Omega, rotation_noise_);
    e.x = F * e.x;
    e.P = F * e.P * F.transpose() + Q;
    e.acceleration.setZero();
    e.cross.setZero();
    e.variance.setZero();
}

void Tracker::predict_ca(Estimate &e, double dt) const
{
    // 增广状态转移为 [F B; 0 I]，按块传播白噪声 jerk 的积分协方差。
    Covariance F = Covariance::Identity(), Q = Covariance::Zero();
    Cross B = Cross::Zero(), Qxa = Cross::Zero();
    Eigen::Matrix4d Qaa = Eigen::Matrix4d::Zero();
    const double t2 = dt * dt, t3 = t2 * dt;
    for (int i = 0; i < 4; ++i)
    {
        const int p = i == 3 ? Theta : i;
        const int v = i == 3 ? Omega : i + 3;
        const double q = i == 3 ? angular_jerk_noise_ : jerk_noise_;
        F(p, v) = dt;
        B(p, i) = t2 / 2;
        B(v, i) = dt;
        Q(p, p) = q * t3 * t2 / 20;
        Q(p, v) = Q(v, p) = q * t2 * t2 / 8;
        Q(v, v) = q * t3 / 3;
        Qxa(p, i) = q * t3 / 6;
        Qxa(v, i) = q * t2 / 2;
        Qaa(i, i) = q * dt;
    }
    const Cross propagated = F * e.cross;
    const Covariance coupling = propagated * B.transpose();
    e.x = F * e.x + B * e.acceleration;
    e.P = F * e.P * F.transpose() + coupling + coupling.transpose() +
          B * e.variance * B.transpose() + Q;
    e.cross = propagated + B * e.variance + Qxa;
    e.variance += Qaa;
}

// 两个分量按矩匹配融合。必须计入模型均值之差，否则会低估切换时的不确定度。
Tracker::Estimate Tracker::mix(const Estimate &cv, const Estimate &ca, double weight)
{
    Estimate out;
    State dx = ca.x - cv.x;
    dx(Theta) = std::remainder(dx(Theta), 2 * pi);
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
        return predict_ca(estimate_, dt);
    if (model_ != Model::IMM)
        return predict_cv(estimate_, dt);

    // 连续时间双状态转移率，避免帧率变化时改变模型平均驻留时间。
    const double rate = cv_to_ca_ + ca_to_cv_;
    const double transition = -std::expm1(-dt * rate) / rate;
    const double to_ca = cv_to_ca_ * transition;
    const double to_cv = ca_to_cv_ * transition;
    const double prior_ca = (1 - ca_weight_) * to_ca + ca_weight_ * (1 - to_cv);
    const double prior_cv = (1 - ca_weight_) * (1 - to_ca) + ca_weight_ * to_cv;
    auto next_cv = mix(cv_, ca_, ca_weight_ * to_cv / prior_cv);
    auto next_ca = mix(cv_, ca_, ca_weight_ * (1 - to_cv) / prior_ca);
    predict_cv(next_cv, dt);
    predict_ca(next_ca, dt);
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
