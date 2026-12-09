#include "plotter.hpp"

#include <cstring>
#include <string>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace
{

// PlotJuggler 用标准 JSON 解析，没有 NaN/Inf 字面量，snprintf 打出的 "nan" 会让整个
// 数据报被拒收（日志里那句 Problem parsing the message），曲线就整段断掉。
// 发包前把它们改写成 0：宁可某个点掉到 0，也不让整包作废。
void scrub_nonfinite(std::string &json)
{
    static constexpr const char *bad[] = {"-nan", "nan", "-inf", "inf"};
    static constexpr const char *good[] = {"-0.0", "0.0", "-0.0", "0.0"};

    for (size_t i = 1; i < json.size();) // i 从 1 起：要看前一字节是不是冒号
    {
        size_t len = 0;
        const char *to = nullptr;
        for (int k = 0; k < 4; ++k)
        {
            len = std::strlen(bad[k]);
            if (json.compare(i, len, bad[k]) == 0)
            {
                to = good[k];
                break;
            }
        }
        // 只改值，不动键名：键名前面是引号，值前面是冒号
        if (!to || json[i - 1] != ':')
        {
            ++i;
            continue;
        }
        json.replace(i, len, to);
        i += std::strlen(to);
    }
}

} // namespace

namespace vision
{

Plotter::Plotter()
{
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    port_ = htons(9870); // 与 PlotJuggler 的 UDP Server 端口一致
    ::inet_pton(AF_INET, "127.0.0.1", &addr_);
}

Plotter::~Plotter()
{
    ::close(fd_);
}

void Plotter::send(const char *json)
{
    std::string payload(json);
    scrub_nonfinite(payload);

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = port_;
    address.sin_addr.s_addr = addr_;
    ::sendto(fd_, payload.c_str(), payload.size(), 0,
             reinterpret_cast<sockaddr *>(&address), sizeof address);
}

} // namespace vision
