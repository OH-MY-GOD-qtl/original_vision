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

    void reset(const motion::Estimate &initial);
    void interact(double dt); // 按先验概率混合两支，供各自的运动模型预测
    bool reweight(double log_cv, double log_ca);
    motion::Estimate fused() const;

  private:
    double cv_to_ca_, ca_to_cv_;
};

} // namespace vision::estimation
