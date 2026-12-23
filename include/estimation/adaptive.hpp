#pragma once

namespace vision::estimation
{

// 按观测维数归一化 NIS，默认四维。每帧更新一次，供下一次 CV 预测使用。
struct AdaptiveNoise
{
    AdaptiveNoise(double tau_s, double max_scale); // 平滑时间常数（s）和倍率上限

    double scale = 1.0; // 当前倍率，无有效观测时向 1 回落

    // dt 为帧间隔，s。用本帧 NIS 总和除以接纳观测数 accepted 和单次观测维数 dimensions
    void update(double dt, double nis_sum, int accepted, int dimensions = 4);

  private:
    double tau_s_, max_scale_;
};

} // namespace vision::estimation
