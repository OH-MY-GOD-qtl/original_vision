// 离线预测回归：交叉协方差、分步传播、Singer 长步长与非法参数。
#include <cmath>
#include <limits>
#include <stdexcept>

#include "motion/prediction.hpp"

// 用非零交叉协方差区分联合传播与两个独立滤波器。
static void check_mixed(vision::motion::Estimate initial)
{
    using namespace vision::motion;
    initial.P(3, Omega) = initial.P(Omega, 3) = 0.25;
    initial.cross(Theta, 0) = 0.25;
    initial.cross(0, 3) = 0.5;
    initial.cross(R1, 3) = 0.25;
    initial.variance(0, 3) = initial.variance(3, 0) = 0.125;
    const auto cv = cv_step(0.5, 2);
    const auto ca = ca_step(0.5, 4);

    auto linear = initial;
    predict(linear, ca, cv);
    if (linear.x[0] != 2.5 || linear.x[Theta] != 1.5 ||
        linear.P(0, Theta) != 0.09375 || linear.P(0, R0) != 0.1875 ||
        linear.acceleration[0] != 4 || linear.acceleration[3] != 0 ||
        !linear.cross.col(3).isZero() || !linear.variance.row(3).isZero() ||
        !linear.variance.col(3).isZero() || linear.cross(Theta, 0) != 0.25)
        throw std::runtime_error("CA 平移与 CV 自转组合传播错误");

    auto angular = initial;
    predict(angular, cv, ca);
    if (angular.x[0] != 2 || angular.x[Theta] != 1 ||
        angular.P(0, Theta) != 0.125 || angular.P(Theta, R1) != 0.03125 ||
        !angular.acceleration.head<3>().isZero() || angular.acceleration[3] != -4 ||
        !angular.cross.leftCols<3>().isZero() || !angular.variance.topRows<3>().isZero() ||
        !angular.variance.leftCols<3>().isZero() || angular.cross(0, 3) != 0.5)
        throw std::runtime_error("CV 平移与 CA 自转组合传播错误");

    auto mixed = initial;
    const auto singer = singer_step(0.02, 0.2, 40);
    predict(mixed, singer, ca_step(0.02, 2));
    if (std::abs(mixed.variance(0, 3) - 0.125 * std::exp(-0.1)) > 1e-12 ||
        !mixed.variance.isApprox(mixed.variance.transpose()))
        throw std::runtime_error("加速度交叉协方差衰减错误");

    try
    {
        predict(mixed, singer, cv);
    }
    catch (const std::invalid_argument &)
    {
        return;
    }
    throw std::runtime_error("未拒绝不同步长的联合预测");
}

static void check_singer()
{
    using namespace vision::motion;
    constexpr double tau = 0.2, q = 40;
    for (double t : {0.0, 0.02, 0.2, 1.0, 2.0, 4.0})
    {
        const auto step = singer_step(t, tau, q);
        const double expected = -0.5 * q * tau * std::expm1(-2 * t / tau);
        if (!step.noise.allFinite() || std::abs(step.noise(2, 2) - expected) > 1e-11)
            throw std::runtime_error("Singer 加速度方差与解析解不符");
    }

    const auto first = singer_step(1.3, tau, q);
    const auto second = singer_step(2.7, tau, q);
    Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
    F(0, 1) = second.dt;
    F.col(2) = second.acceleration;
    const Eigen::Matrix3d combined = F * first.noise * F.transpose() + second.noise;
    if (!combined.isApprox(singer_step(4, tau, q).noise, 1e-11))
        throw std::runtime_error("Singer 不等步长合并后协方差不一致");

    const auto slow = singer_step(0.02, 1e15, q);
    const auto ca = ca_step(0.02, q);
    if (!slow.acceleration.isApprox(ca.acceleration) || !slow.noise.isApprox(ca.noise))
        throw std::runtime_error("Singer 长相关时间极限与 CA 不一致");

    const auto reject = [](double dt, double correlation, double density)
    {
        try
        {
            singer_step(dt, correlation, density);
        }
        catch (const std::invalid_argument &)
        {
            return;
        }
        throw std::runtime_error("Singer 接受了无效参数");
    };
    reject(-0.02, tau, q);
    reject(std::numeric_limits<double>::infinity(), tau, q);
    reject(0.02, 0, q);
    reject(0.02, -tau, q);
    reject(0.02, std::numeric_limits<double>::infinity(), q);
    reject(0.02, tau, -q);
    reject(0.02, tau, std::numeric_limits<double>::quiet_NaN());
}

int main()
{
    using namespace vision::motion;
    Estimate initial;
    initial.x << 1, 2, 3, 2, -1, 0, 0, 3, 0.25, 0.3, 0.1;
    initial.acceleration << 4, 0, -2, -4;
    initial.variance.setIdentity();
    initial.P(3, R0) = initial.P(R0, 3) = 0.25;
    initial.cross(R0, 0) = 0.5;

    check_mixed(initial);
    check_singer();

    auto cv = initial;
    predict_cv(cv, 0.5, 2, 4);
    if (cv.x(0) != 2 || cv.x(Theta) != 1.5 || cv.P(0, R0) != 0.125 ||
        cv.P(3, 3) != 2 || cv.P(Omega, Omega) != 3 || !cv.acceleration.isZero() ||
        !cv.cross.isZero() || !cv.variance.isZero())
        throw std::runtime_error("CV 传播或加速度清零错误");

    auto ca = initial;
    predict_ca(ca, 0.5, 2, 4);
    if (ca.x(0) != 2.5 || ca.x(2) != 2.75 || ca.x(Theta) != 1 || ca.x(Omega) != 1 ||
        ca.P(0, R0) != 0.1875 || ca.variance(0, 0) != 2 || ca.variance(3, 3) != 3 ||
        !ca.acceleration.isApprox(initial.acceleration))
        throw std::runtime_error("CA 传播或几何交叉协方差错误");

    // 同一段连续白噪声过程，中途没有观测时分两次传播应与一次传播相同。
    for (auto predict : {predict_cv, predict_ca})
    {
        auto whole = initial, split = initial;
        predict(whole, 0.5, 2, 4);
        predict(split, 0.1, 2, 4);
        predict(split, 0.4, 2, 4);
        if (!whole.x.isApprox(split.x) || !whole.P.isApprox(split.P) ||
            !whole.cross.isApprox(split.cross) || !whole.variance.isApprox(split.variance) ||
            !whole.acceleration.isApprox(split.acceleration) ||
            !whole.x.tail<3>().isApprox(initial.x.tail<3>()))
            throw std::runtime_error("分步传播不一致或几何状态发生变化");
    }
}
