#pragma once

#include <Eigen/Core>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

namespace vision
{

// 预留：视觉 → 导航，发布瞄准目标位置（哨兵追击用，暂不参与构建）
class Publish2Nav : public rclcpp::Node
{
  public:
    Publish2Nav();
    ~Publish2Nav();

    void start(); // 独立线程里 spin 本节点

    // 话题 auto_aim_target_pos，std_msgs/String，内容 "x,y,z,id"
    void send_data(const Eigen::Vector4d &target_pos);

  private:
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
};

} // namespace vision
