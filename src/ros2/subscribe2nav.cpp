#include "ros2/subscribe2nav.hpp"

#include <chrono>

namespace vision
{

Subscribe2Nav::Subscribe2Nav() : Node("nav_subscriber")
{
    enemy_status_subscription_ = create_subscription<dx_msgs::msg::EnemyStatusMsg>(
        "enemy_status", 10,
        [this](const dx_msgs::msg::EnemyStatusMsg::SharedPtr msg) {
            enemy_status_callback(msg);
        });

    autoaim_target_subscription_ = create_subscription<dx_msgs::msg::AutoaimTargetMsg>(
        "autoaim_target", 10,
        [this](const dx_msgs::msg::AutoaimTargetMsg::SharedPtr msg) {
            autoaim_target_callback(msg);
        });
}

Subscribe2Nav::~Subscribe2Nav() = default;

void Subscribe2Nav::start()
{
    rclcpp::spin(shared_from_this());
}

void Subscribe2Nav::enemy_status_callback(const dx_msgs::msg::EnemyStatusMsg::SharedPtr msg)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        enemy_status_ = *msg;
    }

    enemy_status_counter_++;
    if (enemy_status_counter_ >= 2)
    {
        if (enemy_status_timer_)
            enemy_status_timer_->cancel();
        enemy_status_timer_ = create_wall_timer(std::chrono::milliseconds(1500), [this]() {
            std::lock_guard<std::mutex> lock(mutex_);
            enemy_status_.reset();
            enemy_status_counter_ = 0;
        });
    }
}

void Subscribe2Nav::autoaim_target_callback(const dx_msgs::msg::AutoaimTargetMsg::SharedPtr msg)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        autoaim_target_ = *msg;
    }

    autoaim_target_counter_++;
    if (autoaim_target_counter_ >= 2)
    {
        if (autoaim_target_timer_)
            autoaim_target_timer_->cancel();
        autoaim_target_timer_ = create_wall_timer(std::chrono::milliseconds(1500), [this]() {
            std::lock_guard<std::mutex> lock(mutex_);
            autoaim_target_.reset();
            autoaim_target_counter_ = 0;
        });
    }
}

std::vector<int8_t> Subscribe2Nav::subscribe_enemy_status()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enemy_status_)
        return {};
    return enemy_status_->invincible_enemy_ids;
}

std::vector<int8_t> Subscribe2Nav::subscribe_autoaim_target()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!autoaim_target_)
        return {};
    return autoaim_target_->target_ids;
}

} // namespace vision
