#include "tracker.hpp"

namespace vision
{

bool Tracker::angular_ca(Model branch) const
{
    return rotation_ == Rotation::Follow ? branch == Model::CA : rotation_ == Rotation::CA;
}

bool Tracker::has_acceleration() const
{
    return model_ == Model::CA || model_ == Model::IMM || rotation_ == Rotation::CA;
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
    // 从同一份建轨状态构造各支先验。启用的加速度初始方差对应一秒的 CV 过程噪声。
    const auto initial = [&](Model branch)
    {
        Estimate result = estimate_;
        if (branch == Model::CA)
            result.variance.diagonal().head<3>().setConstant(process_noise_);
        if (angular_ca(branch))
            result.variance(3, 3) = rotation_noise_;
        return result;
    };
    if (model_ == Model::IMM)
    {
        imm_.reset(initial(Model::CV), initial(Model::CA));
        estimate_ = imm_.fused();
    }
    else
        estimate_ = initial(model_);
}

void Tracker::predict(double dt)
{
    const auto advance = [&](Estimate &estimate, Model branch)
    {
        const bool linear_ca = branch == Model::CA;
        const double angular_scale = rotation_ == Rotation::Follow ? adaptive_.scale : 1.0;
        const auto linear = linear_ca ? motion::ca_step(dt, jerk_noise_)
                                      : motion::cv_step(dt, process_noise_ * adaptive_.scale);
        const auto angular = angular_ca(branch) ? motion::ca_step(dt, angular_jerk_noise_)
                                                : motion::cv_step(dt, rotation_noise_ * angular_scale);
        motion::predict(estimate, linear, angular);
    };
    if (model_ != Model::IMM)
        return advance(estimate_, model_);

    imm_.interact(dt);
    advance(imm_.cv, Model::CV);
    advance(imm_.ca, Model::CA);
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
