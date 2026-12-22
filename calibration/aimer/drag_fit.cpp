// 标定：由静止靶的纵向弹着偏差反解空气阻力系数 k
// 用法：./build/calibration/drag_fit configs/auto_aim.yaml 3,5 5,27 7,55   （距离m,偏低mm）
#include <cmath>
#include <cstdio>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace
{

// 二次阻力下的飞行时间，与 Aimer 是同一个式子（改一处要改两处）；k→0 退化成 d/v0
double flight_time(double k, double d, double v0)
{
    return (std::exp(k * d) - 1.0) / (k * v0);
}

// 相对无阻力模型多出来的下坠，mm —— 就是靶纸上量到的那个量
double extra_drop_mm(double k, double d, double v0, double g)
{
    const double t0 = d / v0;
    const double t = flight_time(k, d, v0);
    return 0.5 * g * (t * t - t0 * t0) * 1000.0;
}

} // namespace

int main(int argc, char *argv[])
{
    if (argc < 3) // 没有实测点就别给一个看着像结果的 k
    {
        std::printf("用法：%s <配置> <距离m,偏低mm> ...\n", argv[0]);
        return 1;
    }

    const YAML::Node yaml = YAML::LoadFile(argv[1]);
    const double bullet_speed = yaml["bullet_speed"].as<double>(); // 打靶前先把实测弹速填进去
    const double gravity = yaml["gravity"].as<double>();

    std::vector<double> dist; // 打靶距离，m
    std::vector<double> low;  // 弹着点比瞄准点低多少，mm
    for (int i = 2; i < argc; ++i)
    {
        double d = 0.0;
        double mm = 0.0;
        std::sscanf(argv[i], "%lf,%lf", &d, &mm);
        dist.push_back(d);
        low.push_back(mm);
    }

    // 残差对 k 是 U 型的一维函数，直接扫比二分省事：801 次乘以点数就是微秒级
    double best_k = 0.0;
    double best_err = 1e9;
    for (int i = 1; i <= 800; ++i) // k ∈ [1e-4, 0.08]
    {
        const double k = i * 1e-4;
        double err = 0.0;
        for (size_t j = 0; j < dist.size(); ++j)
        {
            const double diff = extra_drop_mm(k, dist[j], bullet_speed, gravity) - low[j];
            err += diff * diff;
        }
        if (err < best_err)
        {
            best_err = err;
            best_k = k;
        }
    }

    for (size_t j = 0; j < dist.size(); ++j)
        std::printf("%.1fm  实测偏低 %5.1fmm  模型 %5.1fmm\n", dist[j], low[j],
                    extra_drop_mm(best_k, dist[j], bullet_speed, gravity));

    const double rms = std::sqrt(best_err / static_cast<double>(dist.size()));
    std::printf("残差 RMS %.1fmm%s\n", rms,
                rms > 10.0 ? "，太大：散布压过偏差，或不是纯二次阻力" : "");
    std::printf("air_drag_k: %.4f # %zu 组实测反解，弹速 %.1f\n", best_k, dist.size(),
                bullet_speed);
}
