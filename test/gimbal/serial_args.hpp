#pragma once

#include <cstdio>
#include <optional>
#include <string_view>

#include "gimbal.hpp"

namespace bench
{
// 单相机测试只接受配置路径和可选的 --offline。
inline std::optional<vision::SerialMode> parse_mode(int argc, char **argv)
{
    if (argc >= 2 && argv[1][0] != '-')
    {
        if (argc == 2)
            return vision::SerialMode::Default;
        if (argc == 3 && std::string_view(argv[2]) == "--offline")
            return vision::SerialMode::Offline;
    }
    std::fprintf(stderr, "用法：%s configs/auto_aim.yaml [--offline]\n", argv[0]);
    return std::nullopt;
}
} // namespace bench
