#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <dx_msgs/msg/autoaim_target_msg.hpp>
#include <dx_msgs/msg/enemy_status_msg.hpp>

namespace vision
{

// 预留：导航 → 视觉，接收无敌敌人与指定目标（哨兵追击用，暂不参与构建）
class Subscribe2Nav : public rclcpp::Node
{
  public:
    Subscribe2Nav();
    ~Subscribe2Nav();

    void start(); // 独立线程里 spin 本节点

    // 话题 enemy_status，字段 invincible_enemy_ids；1500ms 无新消息清空
    std::vector<int8_t> subscribe_enemy_status();

    // 话题 autoaim_target，字段 target_ids；1500ms 无新消息清空
    std::vector<int8_t> subscribe_autoaim_target();

  private:
    void enemy_status_callback(const dx_msgs::msg::EnemyStatusMsg::SharedPtr msg);
    void autoaim_target_callback(const dx_msgs::msg::AutoaimTargetMsg::SharedPtr msg);

    int enemy_status_counter_ = 0;
    int autoaim_target_counter_ = 0;

    rclcpp::TimerBase::SharedPtr enemy_status_timer_;
    rclcpp::TimerBase::SharedPtr autoaim_target_timer_;

    rclcpp::Subscription<dx_msgs::msg::EnemyStatusMsg>::SharedPtr enemy_status_subscription_;
    rclcpp::Subscription<dx_msgs::msg::AutoaimTargetMsg>::SharedPtr autoaim_target_subscription_;

    std::mutex mutex_;                                             // 保护下面两个最新帧
    std::optional<dx_msgs::msg::EnemyStatusMsg> enemy_status_;     // 导航发来的最新帧
    std::optional<dx_msgs::msg::AutoaimTargetMsg> autoaim_target_; // 导航发来的最新帧
};

} // namespace vision
