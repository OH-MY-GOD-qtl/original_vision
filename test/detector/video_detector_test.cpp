// 视频版 auto_aim_test：不接串口，用视频代替相机，默认无窗口回归；--show 预览
// 绿框检测 / 深绿框滤波后 / 红框预瞄，空格暂停/单步，q 或 Esc 退出
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "aimer.hpp"
#include "angle.hpp"
#include "armor.hpp"
#include "detector.hpp"
#include "gimbal.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "viz.hpp"

namespace
{

using vision::rad2deg;
constexpr double lead_scale = 1.0; // 与 auto_aim_test 一致：击打点相对当前装甲板的位移倍率
constexpr int expected_frames = 687;
constexpr int key_frames[] = {422, 545, 554}; // 画面中装甲板清晰，必须检出的帧号

// 两个分支的基线分开记：classic 稀检且 f527/f528 精修后角点内凹，model 召回高、角点全部合法
struct Expectation
{
    const char *name;
    int min_detected_frames;
    int max_detected_frames;
    int max_armors_per_frame;
    int key_min_armors;
    bool exact_key;   // 关键帧必须恰好 key_min_armors 块且角点合法
    bool all_valid;   // 每帧所有角点都要求 valid_corners
};

Expectation expectation_of(const std::string &detector)
{
    if (detector == "classic")
        return {"classic", 34, 44, 2, 1, true, false};
    if (detector == "model")
        return {"model", 610, 630, 3, 2, false, true};
    throw std::runtime_error("未知 detector 分支，只支持 classic 或 model");
}

void check(bool ok, const char *reason)
{
    if (!ok)
        throw std::runtime_error(reason);
}

bool is_key_frame(int index)
{
    for (const int key : key_frames)
        if (index == key)
            return true;
    return false;
}

// 角点应落在画面内，超出说明几何或精修越界
bool in_image(const std::array<cv::Point2f, 4> &corners, const cv::Size &size)
{
    for (const auto &p : corners)
        if (p.x < 0 || p.y < 0 || p.x > size.width || p.y > size.height)
            return false;
    return true;
}

void check_frame(const Expectation &expect, bool key, const std::vector<vision::Armor> &armors,
                 const cv::Size &size)
{
    check(static_cast<int>(armors.size()) <= expect.max_armors_per_frame, "单帧检出过多");
    for (const auto &armor : armors)
    {
        check(in_image(armor.corners, size), "角点超出画面");
        if (expect.all_valid)
            check(vision::valid_corners(armor.corners), "角点顺序或形状异常");
    }
    if (!key)
        return;
    check(static_cast<int>(armors.size()) >= expect.key_min_armors, "关键帧未检出装甲板");
    if (expect.exact_key)
        check(armors.size() == 1 && vision::valid_corners(armors[0].corners),
              "关键帧检出的装甲板数量或角点异常");
}
} // namespace

int main(int argc, char *argv[])
try
{
    if (argc < 3 || argc > 4)
    {
        std::fprintf(stderr, "用法：%s <配置文件> <视频文件> [--show]\n", argv[0]);
        return 1;
    }
    const std::string config_path = argv[1];
    const std::string video_path = argv[2];
    const bool show = argc == 4 && std::string(argv[3]) == "--show";
    if (argc == 4 && !show)
    {
        std::fprintf(stderr, "用法：%s <配置文件> <视频文件> [--show]\n", argv[0]);
        return 1;
    }

    const auto config = YAML::LoadFile(config_path);
    const auto expect = expectation_of(config["detector"].as<std::string>());

    cv::VideoCapture video(video_path);
    check(video.isOpened(), "无法打开视频");
    const double fps = video.get(cv::CAP_PROP_FPS);
    const std::chrono::microseconds frame_period(
        fps > 0 ? static_cast<long long>(1e6 / fps) : 33333);

    vision::Detector detector(config_path);
    vision::Solver solver(config_path);
    vision::Tracker tracker(config_path);
    vision::Aimer aimer(config_path);
    vision::Gimbal gimbal(config_path, vision::SerialMode::Offline);
    const char *window = "video_detector_test";
    if (show)
        cv::namedWindow(window, cv::WINDOW_NORMAL);

    int frames = 0;
    int detected_frames = 0;
    double total_ms = 0;
    double max_ms = 0;
    bool paused = false;
    auto next_frame = std::chrono::steady_clock::now();
    const auto start_time = next_frame;

    for (;; ++frames)
    {
        cv::Mat img;
        if (!video.read(img))
            break;
        // 视频没有串口，时间用帧间隔合成，暂停不打断跟踪
        const auto frame_time =
            start_time + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             frame_period * frames);

        gimbal.read();
        const auto attitude = gimbal.attitude_at(frame_time);
        solver.set_attitude(attitude.yaw, attitude.pitch);

        const auto t0 = std::chrono::steady_clock::now();
        auto armors = detector.detect(img);
        const double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!armors.empty())
            ++detected_frames;
        total_ms += elapsed;
        max_ms = std::max(max_ms, elapsed);

        if (!show)
            check_frame(expect, is_key_frame(frames), armors, img.size());

        for (auto &armor : armors)
            solver.solve(armor);
        const auto tracked = tracker.track(armors, frame_time);
        auto command = aimer.aim(tracked, gimbal.bullet_speed(), gimbal.yaw(), gimbal.pitch(),
                                 frame_time);
        if (attitude.sample_gap_s < 0)
            command.shoot = false; // 零姿态不能证明实际对准

        if (!show)
            continue;

        for (const auto &armor : armors) // 亮绿：本帧检测且解算成功
        {
            if (armor.solved)
                vision::draw_quad(img, armor.corners, vision::color_detected);
        }
        if (tracked) // 深绿：滤波后每块板的位置
            for (int i = 0; i < vision::Target::armor_count; ++i)
                vision::draw_quad(
                    img, solver.project(tracked->armor(0.0, i), tracked->armor_yaw(0.0, i)),
                    vision::color_tracked);

        if (tracked && vision::has_aim_marker(command)) // 红框：预瞄击打位置
        {
            const auto now = tracked->armor(0.0);
            const auto aim = aimer.aim_point(command);
            const auto box = solver.project(now + lead_scale * (aim - now), command.armor_yaw);
            vision::draw_quad(img, box, vision::color_hit);
            const auto at = vision::center_of(box);
            cv::circle(img, at, 10, vision::color_hit, 2);
            cv::line(img, at - cv::Point2f(16, 0), at + cv::Point2f(16, 0), vision::color_hit, 1);
            cv::line(img, at - cv::Point2f(0, 16), at + cv::Point2f(0, 16), vision::color_hit, 1);
        }

        const char *state = tracked ? vision::track_label(tracked->state)
                                    : (command.control ? "hold" : "return");
        const int mode = vision::Gimbal::mode_of(command);
        cv::putText(img, cv::format("frame %d  %zu armors  %.2f ms", frames, armors.size(), elapsed),
                    {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        cv::putText(img,
                    cv::format("yaw %+.2f  pitch %+.2f  d %.2f  %s", command.yaw * rad2deg,
                               command.pitch * rad2deg, command.distance, state),
                    {20, 72}, cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        cv::putText(img,
                    cv::format("mode %d  shoot %d  empty %d", mode, command.shoot ? 1 : 0,
                               command.is_empty ? 1 : 0),
                    {20, 104}, cv::FONT_HERSHEY_SIMPLEX, 0.7, vision::color_text, 2);
        cv::imshow(window, img);
        const auto now = std::chrono::steady_clock::now();
        const int wait_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(next_frame - now).count());
        const int key = cv::waitKey(paused ? 0 : std::max(1, wait_ms));
        if (key == 'q' || key == 27)
            break;
        if (key == ' ')
            paused = !paused;
        // 按视频帧率放，暂停或卡顿后不补帧
        next_frame += frame_period;
        if (next_frame < std::chrono::steady_clock::now())
            next_frame = std::chrono::steady_clock::now();
    }

    const double avg_ms = frames > 0 ? total_ms / frames : 0;
    if (show)
    {
        std::printf("%s  frames %d  detected %d  avg %.2f ms  max %.2f ms\n", expect.name, frames,
                    detected_frames, avg_ms, max_ms);
        return 0;
    }

    check(frames == expected_frames, "视频帧数与基线不符");
    check(detected_frames >= expect.min_detected_frames &&
              detected_frames <= expect.max_detected_frames,
          "有检出帧数偏离基线");
    std::printf("%s  frames %d  detected %d  avg %.2f ms  max %.2f ms\n", expect.name, frames,
                detected_frames, avg_ms, max_ms);
    return 0;
}
catch (const std::exception &e)
{
    std::fprintf(stderr, "[video_detector_test] %s\n", e.what());
    return 1;
}
