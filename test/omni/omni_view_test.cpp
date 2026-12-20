// 合成 BGR 帧检测及异步时序回归，不加载相机、串口或模型。
#include <algorithm>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "../../apps/omni_view.hpp"
#include "detector.hpp"

namespace
{
using namespace omni;
using namespace std::chrono_literals;
using vision::TrackState;

void check(bool ok, const char *reason)
{
    if (!ok)
        throw std::runtime_error(reason);
}

void check_images(const std::string &path, const std::string &fixture)
{
    const auto config = YAML::LoadFile(fixture);
    check(config["detector"].as<std::string>() == "classic", "合成回归应使用传统检测");
    const auto bgr = config["lightbar_bgr"];
    const cv::Scalar enemy(bgr[0].as<int>(), bgr[1].as<int>(), bgr[2].as<int>());
    const cv::Scalar ally(enemy[2], enemy[1], enemy[0]);
    const auto plate = [](cv::Size size, cv::Scalar color)
    {
        cv::Mat img = cv::Mat::zeros(size, CV_8UC3);
        for (const int x : {size.width / 2 - 40, size.width / 2 + 40})
            cv::rectangle(img, {x, size.height / 2 - 16, 7, 32}, color, cv::FILLED);
        return img;
    };
    vision::Detector front(fixture), rear(fixture);
    const cv::Mat front_plate = plate({1440, 1080}, enemy);
    const cv::Mat rear_plate = plate({640, 480}, enemy);
    const cv::Mat wrong = plate({640, 480}, ally);
    Monitor m(path);
    Time t{};
    m.front(t, false, TrackState::Lost);
    check(rear.detect(wrong).empty(), "后视误收己方颜色");
    for (int k = 1; k <= m.required(); ++k)
    {
        t += 16ms;
        m.front(t - 1ms, false, TrackState::Lost);
        auto boxes = rear.detect(rear_plate);
        check(boxes.size() == 1, "D435 合成灯条检测失败");
        m.rear(t, !boxes.empty());
        const auto expected = k == m.required() ? Status::RearCandidate : Status::Checking;
        check(m.status(t) == expected, "后视连续确认帧数错误");
        m.front(t + 1ms, false, TrackState::Lost);
        check(m.status(t + 1ms) == expected && m.hits() == k, "同一后视帧重复计数");
    }
    m.front(t + 2ms, !front.detect(front_plate).empty(), TrackState::Lost);
    check(m.status(t + 2ms) == Status::FrontBusy && !m.hits(), "前视检测框未阻止后视提示");
}

void check_timing(const std::string &path)
{
    Monitor m(path);
    const auto config = YAML::LoadFile(path)["omni_view"];
    const Ms age(config["max_age_ms"].as<int>());
    const Ms gap(config["rear_max_gap_ms"].as<int>());
    Time t{};
    m.rear(t, true);
    check(m.status(t) == Status::FrontUnavailable, "未收到前视帧就判定前方为空");
    for (auto state : {TrackState::Detecting, TrackState::Tracking, TrackState::TempLost})
    {
        m.front(t += 6ms, false, state);
        m.rear(t, true);
        check(m.status(t) == Status::FrontBusy && !m.hits(), "跟踪或短时丢失时后视抢占");
    }
    m.front(t += 6ms, false, TrackState::Lost);
    m.rear(t - 1ms, true);
    check(m.hits() == 0, "计入前方丢失前的旧后视帧");
    m.rear(t, true);
    m.rear(t, true);
    check(m.hits() == 0 && m.status(t) == Status::RearUnavailable, "重复后视戳未中断确认");
    m.rear(t, true);
    check(!m.rear_fresh(t) && !m.hits(), "连续重复的后视帧被当成新帧");
    m.rear(t += 1ms, true);
    m.front(t += gap, false, TrackState::Lost);
    m.rear(t, true);
    check(m.hits() == std::min(2, m.required()), "后视间隔边界被误拒");
    m.front(t += gap + 1ms, false, TrackState::Lost);
    m.rear(t, true);
    check(m.hits() == 1, "后视断帧仍累计命中");
    m.rear(t += 1ms, false);
    check(m.status(t) == Status::Empty && m.hits() == 0, "后视空帧未清零");
    m.front(t += age + 1ms, false, TrackState::Lost);
    check(m.status(t) == Status::RearUnavailable, "后视断流未过期");
    m.rear(t += age + 1ms, true);
    check(m.status(t) == Status::FrontUnavailable && !m.hits(), "前视断流后仍提示后视");
    m.front(t += 1ms, false, TrackState::Lost);
    m.rear(t, true);
    check(m.hits() == 1, "前视恢复未重新计数");
    m.front(t - 1ms, false, TrackState::Lost);
    check(m.status(t) == Status::FrontUnavailable && !m.hits(), "前视倒序未清零");
    m.front(t, false, TrackState::Lost);
    check(!m.front_fresh(t), "倒序后重放旧前视帧被误判为前方为空");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 3)
        return 1;
    check_images(argv[1], argv[2]);
    check_timing(argv[1]);
}
