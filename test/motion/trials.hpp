// 两个离线实验共用相同种子。默认合并统计，--per-seed 保留逐次配对结果。
#pragma once

#include <iostream>
#include <string_view>

namespace benchmark
{
struct Trials
{
    int first;
    int end;
    bool per_seed;

    void prefix() const
    {
        if (per_seed)
            std::cout << first << ',';
    }
};

template <class Run>
int run_trials(int argc, char **argv, const char *header, Run run)
{
    constexpr int count = 12;
    const std::string_view option = argc == 2 ? argv[1] : "";
    const bool per_seed = option == "--per-seed";
    if (argc > 2 || (argc == 2 && option != "--check" && !per_seed))
    {
        std::cerr << argv[0] << " [--check|--per-seed]\n";
        return 1;
    }
    if (per_seed)
        std::cout << "seed,";
    std::cout << header << '\n';
    if (per_seed)
    {
        for (int seed = 0; seed < count; ++seed)
            run(Trials{seed, seed + 1, true});
    }
    else
        run(Trials{0, option == "--check" ? 1 : count, false});
    return 0;
}
} // namespace benchmark
