// 离线二维小车实验，比较偏置定位点下的联合 EKF 与独立 KF。--check 单次验证后自动退出。
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

#include <Eigen/Cholesky>

#include "angle.hpp"
#include "motion/prediction.hpp"
#include "trials.hpp"

namespace
{
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Pose = Eigen::Vector3d;

constexpr double dt = 0.02;
constexpr int frames = 300;
const Pose sigma(0.02, 0.02, 0.04); // 定位点 x、y 单位 m，朝向单位 rad
const Eigen::Matrix3d R = sigma.cwiseProduct(sigma).asDiagonal();
const Pose spectral_density(0.1, 0.1, 0.2); // 白加速度谱密度，m²/s³ 和 rad²/s³

double wrap(double yaw)
{
    return std::remainder(yaw, 2 * vision::pi);
}

// 小车平面坐标 x 向右、y 向前，朝向从前向右为正。定位点沿车头方向偏置 d 米。
Eigen::Vector2d offset(double yaw, double d)
{
    return {d * std::sin(yaw), d * std::cos(yaw)};
}

Eigen::Vector2d tangent(double yaw, double d)
{
    return {d * std::cos(yaw), -d * std::sin(yaw)};
}

// 状态按 [各轴位置, 各轴速度] 排列。三种方案共用相同的 CV 先验、噪声和更新步骤。
struct Cv
{
    VectorXd state;
    MatrixXd P, F, Q;

    explicit Cv(const VectorXd &q)
    {
        const int n = q.size();
        state = VectorXd::Zero(2 * n);
        F = P = MatrixXd::Identity(2 * n, 2 * n);
        P.topLeftCorner(n, n) *= 0.01;
        Q = MatrixXd::Zero(2 * n, 2 * n);
        for (int i = 0; i < n; ++i)
        {
            const auto step = vision::motion::cv_step(dt, q[i]);
            F(i, i + n) = step.dt;
            Q(i, i) = step.noise(0, 0);
            Q(i, i + n) = Q(i + n, i) = step.noise(0, 1);
            Q(i + n, i + n) = step.noise(1, 1);
        }
    }

    void predict()
    {
        state = F * state;
        P = F * P * F.transpose() + Q;
    }

    void correct(const VectorXd &residual, const MatrixXd &H, const MatrixXd &noise)
    {
        const MatrixXd ph = P * H.transpose();
        const Eigen::LLT<MatrixXd> factor(H * ph + noise);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("新息协方差非正定");
        const MatrixXd gain = factor.solve(ph.transpose()).transpose();
        state += gain * residual;
        P -= gain * ph.transpose();
        P = (0.5 * (P + P.transpose())).eval();
    }
};

struct PoseEstimate
{
    Pose mean;
    Eigen::Matrix3d covariance;
};

struct Joint
{
    Cv pose{spectral_density};

    PoseEstimate step(const Pose &z, double d)
    {
        pose.predict();
        const double yaw = pose.state[2];
        Pose residual = z - pose.state.head<3>();
        residual.head<2>() -= offset(yaw, d);
        residual[2] = wrap(residual[2]);
        Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Identity();
        H.block<2, 1>(0, 2) = tangent(yaw, d);
        pose.correct(residual, H, R);
        return {pose.state.head<3>(), pose.P.topLeftCorner<3, 3>()};
    }
};

// 两种中心观测方案在同一测量朝向处线性化，区别是是否保留位置与朝向的相关项。
PoseEstimate center_measurement(const Pose &z, double d)
{
    PoseEstimate out{z, R};
    out.mean.head<2>() -= offset(z[2], d);
    const Eigen::Vector2d g = tangent(z[2], d);
    out.covariance.topLeftCorner<2, 2>() += R(2, 2) * g * g.transpose();
    out.covariance.topRightCorner<2, 1>() = -R(2, 2) * g;
    out.covariance.bottomLeftCorner<1, 2>() = -R(2, 2) * g.transpose();
    return out;
}

struct JointCenter
{
    Cv pose{spectral_density};

    PoseEstimate step(const Pose &z, double d)
    {
        pose.predict();
        const auto measurement = center_measurement(z, d);
        Pose residual = measurement.mean - pose.state.head<3>();
        residual[2] = wrap(residual[2]);
        pose.correct(residual, Eigen::Matrix<double, 3, 6>::Identity(), measurement.covariance);
        return {pose.state.head<3>(), pose.P.topLeftCorner<3, 3>()};
    }
};

struct Independent
{
    Cv center{spectral_density.head<2>()};
    Cv heading{spectral_density.tail<1>()};

    PoseEstimate step(const Pose &z, double d)
    {
        center.predict();
        heading.predict();
        const auto measurement = center_measurement(z, d);
        center.correct(measurement.mean.head<2>() - center.state.head<2>(),
                       Eigen::Matrix<double, 2, 4>::Identity(),
                       measurement.covariance.topLeftCorner<2, 2>());
        heading.correct(VectorXd::Constant(1, wrap(measurement.mean[2] - heading.state[0])),
                        Eigen::RowVector2d::UnitX(), measurement.covariance.bottomRightCorner<1, 1>());
        PoseEstimate out;
        out.mean << center.state.head<2>(), heading.state[0];
        out.covariance.setZero();
        out.covariance.topLeftCorner<2, 2>() = center.P.topLeftCorner<2, 2>();
        out.covariance(2, 2) = heading.P(0, 0);
        return out;
    }
};

struct Metrics
{
    double position = 0, yaw = 0, nees = 0, micros = 0;
    int samples = 0;

    template <class Filter>
    PoseEstimate sample(Filter &filter, const Pose &truth, const Pose &z, double d)
    {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto out = filter.step(z, d);
        micros += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        Pose error = out.mean - truth;
        error[2] = wrap(error[2]);
        const Eigen::LLT<Eigen::Matrix3d> factor(out.covariance);
        if (factor.info() != Eigen::Success || !error.allFinite())
            throw std::runtime_error("后验位姿无效");
        position += error.head<2>().squaredNorm();
        yaw += error[2] * error[2];
        nees += factor.matrixL().solve(error).squaredNorm();
        ++samples;
        return out;
    }

    void report(const char *scene, double d, const char *model) const
    {
        if (!std::isfinite(position + yaw + nees + micros))
            throw std::runtime_error("非有限统计值");
        std::cout << scene << ',' << d << ',' << model << ',' << samples << ','
                  << 1000 * std::sqrt(position / samples) << ','
                  << vision::rad2deg * std::sqrt(yaw / samples) << ',' << nees / samples << ','
                  << micros / samples << '\n';
    }
};

void run(double d, double amplitude, benchmark::Trials trials)
{
    Metrics joint, transformed, separate;
    for (int seed = trials.first; seed < trials.end; ++seed)
    {
        Joint ekf;
        JointCenter converted;
        Independent kf;
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal;
        for (int i = 1; i <= frames; ++i)
        {
            const double t = dt * i;
            const Pose truth(0.6 * t, 0.2 * t, 1.5 * t + amplitude * std::sin(3 * t));
            Pose z = truth;
            z.head<2>() += offset(truth[2], d);
            for (int j = 0; j < 3; ++j)
                z[j] += sigma[j] * normal(rng);
            z[2] = wrap(z[2]);
            const auto a = joint.sample(ekf, truth, z, d);
            const auto c = transformed.sample(converted, truth, z, d);
            const auto b = separate.sample(kf, truth, z, d);
            if (d == 0 && (!a.mean.isApprox(b.mean, 1e-10) ||
                           !a.covariance.isApprox(b.covariance, 1e-10) ||
                           !a.mean.isApprox(c.mean, 1e-10) ||
                           !a.covariance.isApprox(c.covariance, 1e-10)))
                throw std::runtime_error("零偏置下联合与独立估计不等价");
            if (d > 0 && i == 1 && (a.covariance.block<2, 1>(0, 2).isZero() ||
                                    c.covariance.block<2, 1>(0, 2).isZero() ||
                                    !b.covariance.block<2, 1>(0, 2).isZero()))
                throw std::runtime_error("联合估计丢失中心与朝向交叉协方差");
        }
    }
    const char *scene = amplitude == 0 ? "constant_turn" : "varying_turn";
    trials.prefix();
    joint.report(scene, d, "joint_ekf");
    trials.prefix();
    transformed.report(scene, d, "joint_center");
    trials.prefix();
    separate.report(scene, d, "independent_kf");
}
} // namespace

int main(int argc, char **argv)
{
    constexpr auto header = "scene,offset_m,model,frames,position_rmse_mm,yaw_rmse_deg,nees3,mean_us";
    const auto compare = [](benchmark::Trials trials)
    {
        for (double amplitude : {0.0, 0.4})
            for (double d : {0.0, 0.5})
                run(d, amplitude, trials);
    };
    return benchmark::run_trials(argc, argv, header, compare);
}
