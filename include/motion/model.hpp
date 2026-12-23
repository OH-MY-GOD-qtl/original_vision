#pragma once

#include "motion/prediction.hpp"

namespace vision::motion
{

// 圆心坐标和自转相位共用单轴方程，各自选择模型和过程噪声。
enum class Model { CV, CA };

struct AxisNoise
{
    double acceleration; // CV 白噪声谱密度，m²/s³ 或 rad²/s³
    double jerk;         // CA 白噪声谱密度，m²/s⁵ 或 rad²/s⁵

    // cv_scale 是 CV 加速度谱密度的无量纲倍率，CA 的加加速度谱密度保持固定。
    AxisStep step(Model model, double dt, double cv_scale) const
    {
        return model == Model::CA ? ca_step(dt, jerk) : cv_step(dt, acceleration * cv_scale);
    }
};

} // namespace vision::motion
