#pragma once

#include "motion/prediction.hpp"

namespace vision::estimation
{

// CV 与 CA 的联合估计。两支共享观测，由调用方在副本上完成校正后一起提交。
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
    double cv_to_ca_, ca_to_cv_;
};

} // namespace vision::estimation
