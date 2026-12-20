// 用伪终端代替电控，绝不打开配置里的实际设备。
#include <array>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

#include "../../apps/omni_serial.hpp"

namespace
{
using namespace omni;
using vision::SerialMode;
using namespace std::chrono_literals;

void check(bool ok, const char *reason)
{
    if (!ok)
        throw std::runtime_error(reason);
}

struct Config
{
    char path[64] = "/tmp/omni-rx-XXXXXX";

    Config(YAML::Node cfg, const std::string &port)
    {
        cfg["com_port"] = port;
        const auto yaml = YAML::Dump(cfg);
        const int fd = mkstemp(path);
        check(fd >= 0, "创建测试配置失败");
        const auto written = write(fd, yaml.data(), yaml.size());
        close(fd);
        check(written == static_cast<ssize_t>(yaml.size()), "写测试配置失败");
    }

    ~Config() { unlink(path); }
};

void check_serial(const std::string &path, Ms timeout, int master)
{
    Receiver serial(path, SerialMode::Default);
    check(serial.latest().opened && serial.latest().age_ms == -1 &&
              !serial.at(Clock::now()).usable,
          "首帧前误用零姿态");

    // 电控原始帧，yaw=-0.25，yaw_vel=-0.5，pitch=0.125，pitch_vel=0.625，弹速 24。
    std::array<unsigned char, 28> packet{0x44, 0x58, 0, 0,    0x80, 0xbe, 0,    0,    0, 0xbf,
                                         0,    0,    0, 0x3e, 0,    0,    0x20, 0x3f, 0, 0,
                                         0xc0, 0x41, 7, 0,    0,    0,    0x49, 0xf4};
    const auto send = [&]
    { check(write(master, packet.data(), packet.size()) == 28, "写回传帧失败"); };
    const auto wait_rx = [&]
    {
        const auto end = Clock::now() + 1s;
        while (!serial.latest().valid && Clock::now() < end)
            std::this_thread::sleep_for(1ms);
        check(serial.latest().valid, "未收到有效回传");
    };
    send();
    wait_rx();
    const auto exposure = Clock::now();
    const auto rx = serial.latest();
    check(rx.yaw == 0.25 && rx.yaw_vel == 0.5 && rx.pitch == 0.125 && rx.pitch_vel == 0.625 &&
              rx.bullet_speed == 24,
          "串口姿态、轴角速度或弹速错误");
    check(serial.at(exposure).usable && !serial.at(exposure - 2 * timeout).usable,
          "曝光时间有效性判断错误");

    std::this_thread::sleep_for(timeout + 5ms);
    packet.back() ^= 1;
    send();
    std::this_thread::sleep_for(5ms);
    check(!serial.latest().valid && !serial.at(exposure).usable, "过期回传或错误 CRC 仍可用");
    packet.back() ^= 1;
    send();
    wait_rx();
    check(serial.at(Clock::now()).usable, "恢复接收后仍无法获取姿态");
    char byte;
    check(read(master, &byte, 1) < 0 && errno == EAGAIN, "只读观察期间出现串口回写");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
        return 1;
    const auto cfg = YAML::LoadFile(argv[1]);
    const Ms timeout(cfg["omni_view"]["serial_max_age_ms"].as<int>());
    const int master = posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK);
    check(master >= 0 && grantpt(master) == 0 && unlockpt(master) == 0, "无法创建伪终端");
    const auto port = ptsname(master);
    check(port != nullptr, "无法获取伪终端路径");
    const Config online(cfg, port);
    {
        Receiver skipped(online.path, SerialMode::Offline);
        const auto rx = skipped.latest();
        const auto pose = skipped.at(Clock::now());
        check(!rx.opened && !rx.valid && rx.bullet_speed == cfg["bullet_speed"].as<double>() &&
                  pose.usable && pose.yaw == 0 && pose.pitch == 0 && pose.gap_ms == -1,
              "--offline 应复用零姿态和配置弹速，且无串口样本");
    }
    check_serial(online.path, timeout, master);
    close(master);

    const Config offline(cfg, "");
    Receiver serial(offline.path, SerialMode::Default);
    const auto pose = serial.at(Clock::now());
    check(!serial.latest().opened && serial.latest().bullet_speed == cfg["bullet_speed"].as<double>() &&
              pose.usable && pose.yaw == 0 && pose.pitch == 0 && pose.gap_ms == -1,
          "显式离线模式未使用零姿态");
}
