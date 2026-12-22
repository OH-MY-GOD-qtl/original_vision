#pragma once

namespace vision::estimation
{

// 四维观测的过程噪声倍率。每帧更新一次，供下一次 CV 预测使用。
struct AdaptiveNoise
{
    AdaptiveNoise(double tau_s, double max_scale);

    double scale = 1.0;

    void update(double dt, double nis_sum, int accepted);

  private:
    double tau_s_, max_scale_;
};

} // namespace vision::estimation
