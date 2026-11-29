#include "plotter.hpp"

#include <cstring>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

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
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = port_;
    address.sin_addr.s_addr = addr_;
    ::sendto(fd_, json, std::strlen(json), 0, reinterpret_cast<sockaddr *>(&address),
             sizeof address);
}

} // namespace vision
