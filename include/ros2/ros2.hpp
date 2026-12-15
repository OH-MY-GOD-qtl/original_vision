#pragma once

#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <Eigen/Core>

#include "ros2/publish2nav.hpp"
#include "ros2/subscribe2nav.hpp"

namespace vision
{

// 预留：哨兵追击的导航通讯接口，构造时启动发布与订阅节点，暂不参与构建
class Ros2
{
  public:
    Ros2();
    ~Ros2();

    Ros2(const Ros2 &) = delete; // 节点独占，不许拷贝
    Ros2 &operator=(const Ros2 &) = delete;

    void publish(const Eigen::Vector4d &target_pos); // 视觉 → 导航

    std::vector<int8_t> subscribe_enemy_status();    // 导航 → 视觉
    std::vector<int8_t> subscribe_autoaim_target();

  private:
    std::shared_ptr<Publish2Nav> publish2nav_;
    std::shared_ptr<Subscribe2Nav> subscribe2nav_;

    std::thread publish_spin_thread_;
    std::thread subscribe_spin_thread_;
};

} // namespace vision
