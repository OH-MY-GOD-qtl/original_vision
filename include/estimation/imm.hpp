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

    double stationary() const; // 建轨时采用的 CA 稳态概率

    // dt 为帧间隔，s，依次返回 CV → CA 和 CA → CV 的转移概率
    std::array<double, 2> probabilities(double dt) const;

  private:
    double cv_to_ca_, ca_to_cv_;
};

// 离线双分支 IMM，由调用方逐支预测和校正
struct Imm
{
    Imm(double cv_to_ca, double ca_to_cv); // 连续时间转移率，1/s

    motion::Estimate cv, ca;
    double ca_weight = 0.0; // CA 分支概率，CV 概率为 1 - ca_weight

    // 调用方提供两支完整的初值。重置时原样接收状态与协方差，并恢复稳态概率。
    void reset(const motion::Estimate &cv_initial, const motion::Estimate &ca_initial);
    void interact(double dt); // 按先验概率混合两支，供各自的运动模型预测

    // log_cv 和 log_ca 为两支的观测对数似然，归一化失败时保留原权重
    bool reweight(double log_cv, double log_ca);

    // 融合协方差包含两支均值差异带来的不确定度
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

    // 固定时仅有索引 0，切换时 0 为 CV、1 为 CA
    motion::Model model(std::size_t index) const;

    double prior(std::size_t index) const; // 候选的建轨概率，固定时为 1
};

// 每个分支保留完整的联合状态，构造时一次分配分支和校正工作区。
class JointImm
{
  public:
    // 平移与自转各用 IMM 时共四支，follow 时只保留同类型组合
    JointImm(AxisModels linear, AxisModels angular, bool follow);

    // 仅为 CA 轴设置初始加速度方差，平移用 m²/s⁴，自转用 rad²/s⁴
    void reset(const motion::Estimate &initial, double linear_variance, double angular_variance);

    // 交互后各支预测 dt 秒，两个 scale 仅缩放对应轴的 CV 噪声
    void predict(double dt, motion::AxisNoise linear, motion::AxisNoise angular,
                 double linear_scale, double angular_scale);

    // correct 在 candidate 上校正并写入对数似然 score，任一分支失败则整次回滚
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
        motion::Model linear, angular;            // 该分支的平移方程和自转方程
        double prior;                             // 重置时恢复的联合概率
        double weight = 0;                        // 当前联合概率，随预测和观测更新
        motion::Estimate estimate{}, candidate{}; // 当前估计和本次校正副本
        double score = 0;                         // 校正时写入的观测对数似然
    };

    // 为各支混合预测初值，例如 CA 初值来自 CV 转入和 CA 留下的两部分
    void interact(double dt);

    bool commit(); // 归一化联合概率后提交各支校正结果

    void fuse(); // 合并均值与协方差供外部读取，保留各支状态

    // 按 axis 指定的字段求和，例如平移 CA 概率为 CA/CV 和 CA/CA 两支概率之和
    double marginal(motion::Model Branch::*axis) const;

    AxisModels linear_, angular_;
    std::vector<Branch> branches_;
    motion::Estimate fused_;
};

} // namespace vision::estimation
