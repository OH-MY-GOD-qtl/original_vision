// 双路只读验证。前视海康做解算和跟踪，后视 D435 只做检测。串口只收不发。
// ./build/apps/omni_aim configs/auto_aim.yaml [--headless] [--manual]
// 窗口模式按 q 或 Esc 退出，两种模式都支持 Ctrl+C。
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <poll.h>
#include <unistd.h>

#include <opencv2/highgui.hpp>

#include "camera.hpp"
#include "camera2.hpp"
#include "detector.hpp"
#include "omni_controller.hpp"
#include "omni_serial.hpp"
#include "plotter.hpp"
#include "solver.hpp"
#include "tracker.hpp"
#include "viz.hpp"

namespace
{
using namespace std::chrono_literals;
using namespace omni;

volatile std::sig_atomic_t interrupted = 0;

enum class Side
{
    Front,
    Rear
};

struct View
{
    vision::Frame frame;
    std::vector<vision::Armor> armors;
    vision::TrackState state = vision::TrackState::Lost;
    Exposure exposure;
    double fps = 0;
};

struct Shared
{
    Shared(const std::string &path, bool manual) : controller(path, manual) {}

    std::atomic_bool stop{false};
    std::mutex mutex;
    OmniController controller;
    View front, rear;
};

// 相机和检测器各归一路，锁只保护最新结果。发布后不再改写该帧的像素。
template <class Camera, class Process>
void capture(Camera &camera, vision::Detector &detector, Shared &shared, Side side, bool headless,
             Process process)
{
    vision::Frame frame;
    View &latest = side == Side::Front ? shared.front : shared.rear;
    while (!shared.stop)
    {
        camera.read(frame);
        if (shared.stop)
            return;
        View view;
        view.armors = detector.detect(frame.img);
        view.frame.timestamp = frame.timestamp;
        if (!headless)
            view.frame.img = std::move(frame.img);
        const std::chrono::duration<double> elapsed = frame.timestamp - latest.frame.timestamp;
        if (elapsed.count() > 0 && latest.frame.timestamp != Time{})
            view.fps = 1.0 / elapsed.count();
        // 单帧有框立即抢占，不等 PnP 或窗口刷新。无框时等 Tracker 确认是否 TempLost。
        if (side == Side::Front && !view.armors.empty())
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.controller.front(frame.timestamp, true, view.state, Clock::now());
            // 解算完成前保留上一次跟踪状态，先发布与抢占事件同帧的框和图像。
            view.state = latest.state;
            latest = view;
        }
        process(view);
        std::lock_guard<std::mutex> lock(shared.mutex);
        if (side == Side::Rear)
            shared.controller.rear(frame.timestamp, !view.armors.empty(), Clock::now());
        else if (view.armors.empty())
            shared.controller.front(frame.timestamp, false, view.state, Clock::now());
        latest = std::move(view);
    }
}

const char *label(Status status)
{
    switch (status)
    {
    case Status::FrontUnavailable:
        return "FRONT UNAVAILABLE";
    case Status::FrontBusy:
        return "FRONT PRIORITY";
    case Status::RearUnavailable:
        return "REAR UNAVAILABLE";
    case Status::Empty:
        return "EMPTY";
    case Status::Checking:
        return "REAR CHECKING";
    case Status::RearCandidate:
        return "REAR CANDIDATE";
    }
    return "UNKNOWN";
}

double age_ms(const View &view, Time now)
{
    if (view.frame.timestamp == Time{})
        return -1;
    return std::chrono::duration<double, std::milli>(now - view.frame.timestamp).count();
}

void draw(cv::Mat panel, const View &view, const char *name, Time now, bool fresh)
{
    const auto &img = view.frame.img;
    if (fresh && !img.empty())
    {
        cv::resize(img, panel, panel.size(), 0, 0, cv::INTER_LINEAR);
        for (const auto &armor : view.armors)
        {
            auto corners = armor.corners;
            for (auto &pt : corners)
            {
                pt.x *= static_cast<float>(panel.cols) / img.cols;
                pt.y *= static_cast<float>(panel.rows) / img.rows;
            }
            vision::draw_quad(panel, corners, vision::color_detected);
        }
    }
    else
        panel.setTo(cv::Scalar(30, 30, 30));
    const auto text = fresh ? cv::format("%s  %.0f fps  %.1f ms  boxes %zu", name, view.fps,
                                         age_ms(view, now), view.armors.size())
                            : cv::format("%s  NO FRESH FRAME", name);
    cv::putText(panel, text, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.65, vision::color_text, 2);
}

// PlotJuggler 看同一观察时刻的两路最新结果。曝光时间和串口接收时间分别计算。
void publish(vision::Plotter &plotter, Time now, const View &front, const View &rear, bool front_ok,
             bool rear_ok, Status status, int hits, const Feedback &rx, const TurnInfo &turn)
{
    using vision::rad2deg;
    const auto &a = front.exposure;
    char json[2048];
    const int n = std::snprintf(
        json, sizeof json,
        R"({"timestamp":%.6f,"data":{)"
        R"("gimbal/enabled":%d,"gimbal/rx_valid":%d,"gimbal/rx_age_ms":%.3f,)"
        R"("gimbal/yaw_deg":%.3f,"gimbal/pitch_deg":%.3f,)"
        R"("gimbal/yaw_vel_deg":%.3f,"gimbal/pitch_vel_deg":%.3f,"gimbal/bullet_speed":%.2f,)"
        R"("gimbal/sample_gap_ms":%.3f,"front/pose_valid":%d,)"
        R"("front/yaw_deg":%.3f,"front/pitch_deg":%.3f,)"
        R"("front/fresh":%d,"front/fps":%.1f,"front/age_ms":%.3f,"front/armors":%zu,"front/state":%d,)"
        R"("rear/fresh":%d,"rear/fps":%.1f,"rear/age_ms":%.3f,"rear/armors":%zu,"rear/hits":%d,)"
        R"("omni/state":%d,"omni/rear_candidate":%d,"omni/front_priority":%d,)"
        R"("omni/turn_state":%d,"omni/task_id":%u,"omni/turn_angle_deg":%.2f,)"
        R"("omni/turn_elapsed_ms":%lld,"omni/cooldown_ms":%lld,"omni/turn_requests":%u,)"
        R"("omni/front_interrupts":%u,"omni/turn_completed":%u,"omni/turn_timeouts":%u}})",
        std::chrono::duration<double>(now.time_since_epoch()).count(), rx.enabled, rx.valid,
        rx.age_ms, rx.yaw * rad2deg, rx.pitch * rad2deg, rx.yaw_vel * rad2deg,
        rx.pitch_vel * rad2deg, rx.bullet_speed, a.gap_ms, front_ok && a.usable, a.yaw * rad2deg,
        a.pitch * rad2deg, front_ok, front_ok ? front.fps : 0, age_ms(front, now),
        front_ok ? front.armors.size() : 0, front_ok ? static_cast<int>(front.state) : -1, rear_ok,
        rear_ok ? rear.fps : 0, age_ms(rear, now), rear_ok ? rear.armors.size() : 0, hits,
        static_cast<int>(status), status == Status::RearCandidate, status == Status::FrontBusy,
        static_cast<int>(turn.state), turn.id, turn.angle,
        static_cast<long long>(turn.elapsed.count()), static_cast<long long>(turn.cooldown.count()),
        turn.id, turn.interrupts, turn.completed, turn.timeouts);
    if (n > 0 && static_cast<size_t>(n) < sizeof json)
        plotter.send(json);
}

// 无窗口时通过终端输入单字符并回车，未输入时继续采样。
int terminal_key()
{
    pollfd input{STDIN_FILENO, POLLIN, 0};
    char key;
    if (poll(&input, 1, 0) > 0 && (input.revents & POLLIN) && read(STDIN_FILENO, &key, 1) == 1)
        return key;
    return -1;
}

void observe(Shared &shared, const Receiver &serial, bool headless, bool manual,
             const std::future<void> &front_task, const std::future<void> &rear_task)
{
    vision::Plotter plotter;
    const char *window = "omni_aim | read only";
    cv::Mat canvas;
    if (!headless)
    {
        cv::namedWindow(window, cv::WINDOW_NORMAL);
        canvas.create(575, 1280, CV_8UC3);
    }
    std::optional<Status> previous;
    bool last_valid = false;
    Time last_log{};
    TurnInfo previous_turn;
    const auto &monitor = shared.controller.monitor();
    const char *mode = manual ? "MANUAL [a start, d done, s stopped]" : "AUTO SIM";
    std::printf("READ ONLY   %s   Ctrl+C quit\n", mode);
    while (!interrupted && front_task.wait_for(0ms) != std::future_status::ready &&
           rear_task.wait_for(0ms) != std::future_status::ready)
    {
        View front, rear;
        Status status;
        TurnInfo turn;
        Time now;
        int hits;
        bool front_ok, rear_ok;
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            now = Clock::now();
            if (manual)
                shared.controller.tick(now);
            else
                shared.controller.simulate(previous_turn, now);
            turn = shared.controller.snapshot(now);
            status = monitor.status(now);
            front_ok = monitor.front_fresh(now);
            rear_ok = monitor.rear_fresh(now);
            hits = front_ok && rear_ok ? monitor.hits() : 0;
            front = shared.front;
            rear = shared.rear;
        }
        const auto rx = serial.latest();
        publish(plotter, now, front, rear, front_ok, rear_ok, status, hits, rx, turn);
        const char *link = !rx.enabled ? "OFF" : (rx.valid ? "OK" : "INVALID");
        const auto info =
            cv::format("READ ONLY   %s   front %s   rear %d/%d   RX %s %.1f ms", label(status),
                       front_ok ? vision::track_label(front.state) : "n/a", hits,
                       monitor.required(), link, rx.age_ms);
        const auto task =
            cv::format("%s   #%u %.1f deg %s   %ld ms   cool %ld ms   interrupts %u", mode, turn.id,
                       turn.angle, turn_label(turn.state), long(turn.elapsed.count()),
                       long(turn.cooldown.count()), turn.interrupts);
        if (previous != status || previous_turn.state != turn.state || last_valid != rx.valid ||
            now - last_log >= 1s)
        {
            std::printf("%s   front %.0f fps %.1f ms %zu boxes   rear %.0f fps %.1f ms %zu boxes\n",
                        info.c_str(), front_ok ? front.fps : 0, age_ms(front, now),
                        front_ok ? front.armors.size() : 0, rear_ok ? rear.fps : 0,
                        age_ms(rear, now), rear_ok ? rear.armors.size() : 0);
            std::printf("%s\n", task.c_str());
            std::fflush(stdout);
            previous = status;
            last_valid = rx.valid;
            last_log = now;
        }
        previous_turn = turn;
        int key;
        if (headless)
        {
            std::this_thread::sleep_for(10ms);
            key = manual ? terminal_key() : -1;
        }
        else
        {
            draw(canvas({0, 0, 640, 480}), front, "HIK FRONT", now, front_ok);
            draw(canvas({640, 0, 640, 480}), rear, "D435 REAR", now, rear_ok);
            canvas.rowRange(480, canvas.rows).setTo(cv::Scalar(20, 20, 20));
            cv::putText(canvas, info, {15, 512}, cv::FONT_HERSHEY_SIMPLEX, 0.75,
                        status == Status::RearCandidate ? vision::color_text : cv::Scalar::all(235),
                        2);
            cv::putText(canvas, task, {15, 555}, cv::FONT_HERSHEY_SIMPLEX, 0.6, vision::color_text,
                        2);
            cv::imshow(window, canvas);
            key = cv::waitKey(10);
            if (cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) == 0)
                break;
        }
        if (key == 'q' || key == 27)
            break;
        if (manual && (key == 'a' || key == 'd' || key == 's'))
        {
            const auto event = key == 'a'   ? TurnReply::Started
                               : key == 'd' ? TurnReply::Completed
                                            : TurnReply::Stopped;
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.controller.reply(turn.id, event, Clock::now());
        }
    }
}
} // namespace

int main(int argc, char **argv)
try
{
    bool headless = false, manual = false;
    for (int i = 2; i < argc; ++i)
    {
        const std::string option = argv[i];
        if (option == "--headless")
            headless = true;
        else if (option == "--manual")
            manual = true;
        else
            throw std::invalid_argument("未知选项 " + option);
    }
    if (argc < 2 || std::string(argv[1]) == "--help")
    {
        std::printf("用法：%s configs/auto_aim.yaml [--headless] [--manual]\n"
                    "只读模拟，手动反馈 a 开始 / d 完成 / s 停止，终端模式需回车。\n",
                    argv[0]);
        return argc < 2 ? 1 : 0;
    }
    const std::string path = argv[1];
    Shared shared(path, manual);
    // Detector 构造会设置 OpenCV 全局线程数，两个实例都在启动采集前建好。
    vision::Detector front_detector(path), rear_detector(path);
    vision::Solver solver(path);
    vision::Tracker tracker(path);
    vision::Camera front(path);
    vision::Camera2 rear(path);
    std::signal(SIGINT, [](int) { interrupted = 1; });
    Receiver serial(path);
    const auto track = [&](View &view)
    {
        const auto t = view.frame.timestamp;
        view.exposure = serial.at(t);
        if (view.exposure.usable)
        {
            solver.set_attitude(view.exposure.yaw, view.exposure.pitch);
            for (auto &armor : view.armors)
                solver.solve(armor);
        }
        // 缺姿态时只保留检测框。Tracker 会跳过未解算的框，前视优先判断仍然有效。
        const auto target = tracker.track(view.armors, t);
        view.state = target ? target->state : vision::TrackState::Lost;
    };
    const auto run_front = [&]
    { capture(front, front_detector, shared, Side::Front, headless, track); };
    const auto run_rear = [&]
    { capture(rear, rear_detector, shared, Side::Rear, headless, [](View &) {}); };
    auto front_task = std::async(std::launch::async, run_front);
    std::future<void> rear_task;
    std::exception_ptr error;
    try
    {
        rear_task = std::async(std::launch::async, run_rear);
        observe(shared, serial, headless, manual, front_task, rear_task);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    shared.stop = true;
    // 现有相机 read 在断线重连时无法取消。避免用户关窗后一直等离线设备。
    for (auto task : {&front_task, &rear_task})
    {
        if (!task->valid())
            continue;
        if (task->wait_for(2s) != std::future_status::ready)
        {
            std::fprintf(stderr, "相机读取仍在阻塞，结束只读进程\n");
            std::_Exit(EXIT_FAILURE);
        }
        try
        {
            task->get();
        }
        catch (...)
        {
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
    return 0;
}
catch (const std::exception &e)
{
    std::fprintf(stderr, "[omni_aim] %s\n", e.what());
    return 1;
}
