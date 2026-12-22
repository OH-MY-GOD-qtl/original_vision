#pragma once

#include <cstdint>

namespace vision
{

// 观察、测试和标定程序使用。每行 JSON 作为一个 UDP 数据报发送给本机 PlotJuggler。
class Plotter
{
  public:
    Plotter(); // 目标固定 127.0.0.1:9870，与 PlotJuggler 的 UDP Server 端口一致
    ~Plotter();

    Plotter(const Plotter &) = delete; // socket 独占
    Plotter &operator=(const Plotter &) = delete;

    // 一次一个数据报：{"timestamp": 秒, "data": {键: 值}}
    void send(const char *json);

  private:
    int fd_ = -1;       // UDP socket
    uint32_t addr_ = 0; // 目标地址，网络序
    uint16_t port_ = 0; // 目标端口，网络序
};

} // namespace vision
