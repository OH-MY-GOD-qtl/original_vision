#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "motion/model.hpp"

namespace vision::estimation
{

// 连续时间二状态转移率，单位 1/s。
struct Transition
{
    Transition(double cv_to_ca, double ca_to_cv);
    double stationary() const;
    std::array<double, 2> probabilities(double dt) const;

  private:
    double cv_to_ca_, ca_to_cv_;
};

struct Imm
{
    Imm(double cv_to_ca, double ca_to_cv); // 连续时间转移率，1/s

    motion::Estimate cv, ca;
    double ca_weight = 0.0;

    // 调用方提供两支完整的初值。重置时原样接收状态与协方差，并恢复稳态概率。
    void reset(const motion::Estimate &cv_initial, const motion::Estimate &ca_initial);
    void interact(double dt); // 按先验概率混合两支，供各自的运动模型预测
    bool reweight(double log_cv, double log_ca);
    motion::Estimate fused() const;

  private:
    Transition transition_;
};

// 固定模型只有一个候选。IMM 当前使用 CV、CA 两个候选。
struct AxisModels
{
    motion::Model fixed;
    bool switching;
    Transition transition;

    std::size_t size() const { return switching ? 2 : 1; }
    motion::Model model(std::size_t index) const;
    double prior(std::size_t index) const;
};

// 每个分支保留完整的联合状态，构造时一次分配分支和校正工作区。
class JointImm
{
  public:
    JointImm(AxisModels linear, AxisModels angular, bool follow);
    void reset(const motion::Estimate &initial, double linear_variance, double angular_variance);
    void predict(double dt, motion::AxisNoise linear, motion::AxisNoise angular,
                 double linear_scale, double angular_scale);

    // 对同一观测逐支重新线性化，任一校正失败时保留所有先验。
    template <typename Correct> bool update(Correct correct)
    {
        for (auto &b : branches_)
        {
            b.candidate = b.estimate;
            if (!correct(b.candidate, b.score) || !std::isfinite(b.score))
                return false;
        }
        return commit();
    }

    const motion::Estimate &estimate() const;
    double linear_weight() const;
    double angular_weight() const;

  private:
    struct Branch
    {
        motion::Model linear, angular;
        double prior;
        double weight = 0;
        motion::Estimate estimate{}, candidate{};
        double score = 0;
    };

    void interact(double dt);
    bool commit();
    void fuse();
    double marginal(motion::Model Branch::*axis) const;

    AxisModels linear_, angular_;
    std::vector<Branch> branches_;
    motion::Estimate fused_;
};

} // namespace vision::estimation
