#pragma once

#include "estimation/adaptive.hpp"
#include "estimation/imm.hpp"

namespace vision::estimation
{

enum class Strategy { Fixed, Adaptive, IMM, Follow };

struct AxisConfig
{
    Strategy strategy;
    motion::Model model; // 固定策略使用的方程
    motion::AxisNoise noise;
    Transition transition;
};

class MotionFilter
{
  public:
    MotionFilter(AxisConfig linear, AxisConfig angular, AdaptiveNoise adaptive);
    void reset(const motion::Estimate &initial);
    void predict(double dt);
    template <typename Correct> bool update(Correct correct) { return bank_.update(correct); }
    void finish_frame(double dt, double nis_sum, int accepted);

    const motion::Estimate &estimate() const { return bank_.estimate(); }
    double linear_weight() const { return bank_.linear_weight(); }
    double angular_weight() const { return bank_.angular_weight(); }
    double noise_scale() const { return adaptive_.scale; }

  private:
    motion::AxisNoise linear_noise_, angular_noise_;
    bool adaptive_enabled_, follow_;
    AdaptiveNoise adaptive_;
    JointImm bank_;
};

} // namespace vision::estimation
