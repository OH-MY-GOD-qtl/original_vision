#pragma once

#include "estimation/adaptive.hpp"
#include "estimation/imm.hpp"

namespace vision::estimation
{

// Adaptive 仅用于平移 CV。Follow 让自转跟随平移的模型与倍率，角噪声单独配置
enum class Strategy { Fixed, Adaptive, IMM, Follow };

struct AxisConfig
{
    Strategy strategy;       // 固定模型、自适应、IMM 或跟随
    motion::Model model;     // 固定策略使用的 CV 或 CA 方程
    motion::AxisNoise noise; // 该轴的过程噪声谱密度
    Transition transition;   // IMM 的 CV 与 CA 转移率，1/s
};

// 首帧 reset 建轨。后续每帧按 predict → update（每块匹配板一次）→ finish_frame 调用。
class MotionFilter
{
  public:
    MotionFilter(AxisConfig linear, AxisConfig angular, AdaptiveNoise adaptive);

    // 用同一先验建轨，恢复稳态概率和 1 倍过程噪声
    void reset(const motion::Estimate &initial);

    void predict(double dt); // dt 为帧间隔，s，空帧也预测

    // correct 用同一观测和板号校正各分支，全部成功才提交
    template <typename Correct> bool update(Correct correct) { return bank_.update(correct); }

    // 用本帧接纳的观测数 accepted 和 NIS 总和 nis_sum 更新下一帧倍率
    void finish_frame(double dt, double nis_sum, int accepted);

    // 返回当前估计的引用，预测后为先验，校正后为后验
    const motion::Estimate &estimate() const { return bank_.estimate(); }

    double linear_weight() const { return bank_.linear_weight(); }   // 平移采用 CA 的概率
    double angular_weight() const { return bank_.angular_weight(); } // 自转采用 CA 的概率
    double noise_scale() const { return adaptive_.scale; }           // 下一帧 CV 过程噪声倍率

  private:
    motion::AxisNoise linear_noise_, angular_noise_;
    bool adaptive_enabled_, follow_;
    AdaptiveNoise adaptive_;
    JointImm bank_;
};

} // namespace vision::estimation
