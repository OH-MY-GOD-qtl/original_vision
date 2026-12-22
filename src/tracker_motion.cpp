#include "tracker.hpp"

namespace vision
{

bool Tracker::has_acceleration() const
{
    return model_ == Model::CA || model_ == Model::IMM;
}

double Tracker::ca_weight() const
{
    if (model_ == Model::IMM)
        return imm_.ca_weight;
    return model_ == Model::CA ? 1.0 : 0.0;
}

void Tracker::start_motion()
{
    adaptive_.scale = 1.0;
    if (!has_acceleration())
        return;

    // 加速度初始方差对应一秒的 CV 过程噪声。
    estimate_.variance.diagonal() << process_noise_, process_noise_, process_noise_, rotation_noise_;
    if (model_ == Model::IMM)
    {
        imm_.reset(estimate_);
        estimate_ = imm_.fused();
    }
}

void Tracker::predict(double dt)
{
    if (model_ == Model::CA)
        return motion::predict_ca(estimate_, dt, jerk_noise_, angular_jerk_noise_);
    const double linear_noise = process_noise_ * adaptive_.scale;
    const double angular_noise = rotation_noise_ * adaptive_.scale;
    if (model_ != Model::IMM)
        return motion::predict_cv(estimate_, dt, linear_noise, angular_noise);

    imm_.interact(dt);
    motion::predict_cv(imm_.cv, dt, linear_noise, angular_noise);
    motion::predict_ca(imm_.ca, dt, jerk_noise_, angular_jerk_noise_);
    estimate_ = imm_.fused();
}

bool Tracker::update(const ArmorPose &armor, int i)
{
    double log_cv, log_ca;
    if (model_ != Model::IMM)
        return correct(estimate_, armor, i, log_cv);

    // 同一检测、同一板号更新两支。任一更新越过几何边界时整次回滚。
    auto next = imm_;
    if (!correct(next.cv, armor, i, log_cv) || !correct(next.ca, armor, i, log_ca) ||
        !next.reweight(log_cv, log_ca))
        return false;
    imm_ = next;
    estimate_ = imm_.fused();
    return true;
}

} // namespace vision
