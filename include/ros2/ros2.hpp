#pragma once

#include <memory>
#include <thread>

#include <Eigen/Core>

#include "ros2/publish2nav.hpp"

namespace vision
{

// 预留：哨兵追击的导航通讯接口，构造时启动发布节点，暂不参与构建
class Ros2
{
  public:
    Ros2();
    ~Ros2();

    Ros2(const Ros2 &) = delete; // 节点独占，不许拷贝
    Ros2 &operator=(const Ros2 &) = delete;

    void publish(const Eigen::Vector4d &target_pos); // 视觉 → 导航

  private:
    std::shared_ptr<Publish2Nav> publish2nav_;
    std::thread publish_spin_thread_;
};

} // namespace vision
