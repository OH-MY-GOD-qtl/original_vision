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

// 联合分支只混合同一行或列，两个输入概率之和可以小于 1。
void interact_pair(Estimate &cv, Estimate &ca, double &cv_weight, double &ca_weight,
                   std::array<double, 2> probabilities)
{
    const auto [to_ca, to_cv] = probabilities;
    const double p = cv_weight * (1 - to_ca) + ca_weight * to_cv;
    const double q = cv_weight * to_ca + ca_weight * (1 - to_cv);
    const auto old_cv = cv;
    if (p > 0)
        cv = mix(old_cv, ca, ca_weight * to_cv / p);
    if (q > 0)
        ca = mix(old_cv, ca, ca_weight * (1 - to_cv) / q);
    cv_weight = p;
    ca_weight = q;
}

// score 输入为对数似然，输出为未归一化的后验。归一化成功前不改原权重。
template <typename Branches> bool normalize(Branches &branches)
{
    double peak = -INFINITY;
    for (auto &b : branches)
    {
        if (!std::isfinite(b.score))
            return false;
        b.score = b.weight == 0 ? -INFINITY : b.score + std::log(b.weight);
        peak = std::max(peak, b.score);
    }
    if (!std::isfinite(peak))
        return false;
    double total = 0;
    for (auto &b : branches)
    {
        b.score = std::exp(b.score - peak);
        total += b.score;
    }
    if (!(total > 0))
        return false;
    for (auto &b : branches)
        b.weight = b.score / total;
    return true;
}
} // namespace

Transition::Transition(double cv_to_ca, double ca_to_cv) : cv_to_ca_(cv_to_ca), ca_to_cv_(ca_to_cv)
{
    if (!(cv_to_ca > 0 && ca_to_cv > 0 && std::isfinite(cv_to_ca + ca_to_cv)))
        throw std::invalid_argument("IMM 转移率必须为正且总和有限");
}

double Transition::stationary() const
{
    return cv_to_ca_ / (cv_to_ca_ + ca_to_cv_);
}

std::array<double, 2> Transition::probabilities(double dt) const
{
    const double rate = cv_to_ca_ + ca_to_cv_;
    const double transition = -std::expm1(-dt * rate) / rate;
    return {cv_to_ca_ * transition, ca_to_cv_ * transition};
}

Imm::Imm(double cv_to_ca, double ca_to_cv) : transition_(cv_to_ca, ca_to_cv) {}

void Imm::reset(const Estimate &cv_initial, const Estimate &ca_initial)
{
    ca_weight = transition_.stationary();
    cv = cv_initial;
    ca = ca_initial;
}

void Imm::interact(double dt)
{
    double cv_weight = 1 - ca_weight;
    interact_pair(cv, ca, cv_weight, ca_weight, transition_.probabilities(dt));
}

bool Imm::reweight(double log_cv, double log_ca)
{
    struct Evidence
    {
        double weight, score;
    };
    Evidence pair[] = {{1 - ca_weight, log_cv}, {ca_weight, log_ca}};
    if (!normalize(pair))
        return false;
    ca_weight = pair[1].weight;
    return true;
}

Estimate Imm::fused() const
{
    return mix(cv, ca, ca_weight);
}

using motion::Model;

Model AxisModels::model(std::size_t index) const
{
    if (!switching)
        return fixed;
    return index == 0 ? Model::CV : Model::CA;
}

double AxisModels::prior(std::size_t index) const
{
    if (!switching)
        return 1;
    const double p = transition.stationary();
    return index == 0 ? 1 - p : p;
}

JointImm::JointImm(AxisModels linear, AxisModels angular, bool follow)
    : linear_(linear), angular_(angular)
{
    if (follow && angular.switching)
        throw std::invalid_argument("跟随与独立自转切换不能同时启用");
    branches_.reserve(linear.size() * angular.size());
    for (size_t a = 0; a < angular.size(); ++a)
        for (size_t l = 0; l < linear.size(); ++l)
        {
            const Model translation = linear.model(l);
            const Model rotation = follow ? translation : angular.model(a);
            branches_.push_back({translation, rotation, linear.prior(l) * angular.prior(a)});
        }
}

void JointImm::reset(const Estimate &initial, double linear_variance, double angular_variance)
{
    for (auto &b : branches_)
    {
        b.weight = b.prior;
        b.estimate = initial;
        if (b.linear == Model::CA)
            b.estimate.variance.diagonal().head<3>().setConstant(linear_variance);
        if (b.angular == Model::CA)
            b.estimate.variance(3, 3) = angular_variance;
    }
    fuse();
}

void JointImm::interact(double dt)
{
    // 按两个轴依次混合，相当于应用两套转移矩阵的 Kronecker 积。
    // 使用联合概率质量，不能用边缘概率的乘积覆盖上一帧的后验相关性。
    const auto mix_pair = [](Branch &cv, Branch &ca, std::array<double, 2> probabilities)
    {
        interact_pair(cv.estimate, ca.estimate, cv.weight, ca.weight, probabilities);
    };
    // 每行对应一个自转候选，每列对应一个平移候选。
    const size_t cols = linear_.size();
    if (linear_.switching)
    {
        const auto probabilities = linear_.transition.probabilities(dt);
        for (size_t row = 0; row < angular_.size(); ++row)
            mix_pair(branches_[row * cols], branches_[row * cols + 1], probabilities);
    }
    if (angular_.switching)
    {
        const auto probabilities = angular_.transition.probabilities(dt);
        for (size_t col = 0; col < cols; ++col)
            mix_pair(branches_[col], branches_[cols + col], probabilities);
    }
}

void JointImm::predict(double dt, motion::AxisNoise linear, motion::AxisNoise angular,
                       double linear_scale, double angular_scale)
{
    interact(dt);
    for (auto &b : branches_)
        motion::predict(b.estimate, linear.step(b.linear, dt, linear_scale),
                        angular.step(b.angular, dt, angular_scale));
    fuse();
}

bool JointImm::commit()
{
    if (branches_.size() > 1 && !normalize(branches_))
        return false;
    for (auto &b : branches_)
        b.estimate = b.candidate;
    fuse();
    return true;
}

void JointImm::fuse()
{
    if (branches_.size() == 1)
        return;
    fused_ = branches_.front().estimate;
    double mass = branches_.front().weight;
    for (size_t i = 1; i < branches_.size(); ++i)
    {
        const auto &b = branches_[i];
        mass += b.weight;
        if (b.weight > 0)
            fused_ = mix(fused_, b.estimate, b.weight / mass);
    }
}

const Estimate &JointImm::estimate() const
{
    return branches_.size() == 1 ? branches_.front().estimate : fused_;
}

double JointImm::marginal(Model Branch::*axis) const
{
    double p = 0;
    bool all_ca = true;
    for (const auto &b : branches_)
    {
        if (b.*axis == Model::CA)
            p += b.weight;
        else
            all_ca = false;
    }
    return all_ca ? 1.0 : p;
}

double JointImm::linear_weight() const
{
    return marginal(&Branch::linear);
}

double JointImm::angular_weight() const
{
    return marginal(&Branch::angular);
}

} // namespace vision::estimation
