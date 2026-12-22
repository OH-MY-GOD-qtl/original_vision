// 离线运动模型回归：检查均值、几何交叉协方差和不同步长下的传播一致性。
#include <stdexcept>

#include "motion/prediction.hpp"

int main()
{
    using namespace vision::motion;
    Estimate initial;
    initial.x << 1, 2, 3, 2, -1, 0, 0, 3, 0.25, 0.3, 0.1;
    initial.acceleration << 4, 0, -2, -4;
    initial.variance.setIdentity();
    initial.P(3, R0) = initial.P(R0, 3) = 0.25;
    initial.cross(R0, 0) = 0.5;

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
