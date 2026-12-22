#include "tools/plotter.hpp"

#include <cstring>
#include <string>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace
{

// PlotJuggler 用标准 JSON 解析，nan/inf 字面量会让整个数据报被拒收，曲线整段断掉，发包前改写成 0
void scrub_nonfinite(std::string &json)
{
    for (const char *token : {"-nan", "nan", "-inf", "inf"})
    {
        const size_t len = std::strlen(token);
        for (size_t at = json.find(token); at != std::string::npos; at = json.find(token, at + 1))
        {
            if (at > 0 && json[at - 1] == ':') // 只改值，不动键名：值前面是冒号
                json.replace(at, len, "0");
        }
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
