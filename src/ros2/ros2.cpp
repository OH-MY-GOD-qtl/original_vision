#include "ros2/ros2.hpp"

namespace vision
{

Ros2::Ros2()
{
    rclcpp::init(0, nullptr);

    publish2nav_ = std::make_shared<Publish2Nav>();
    publish_spin_thread_ = std::thread([this]() { publish2nav_->start(); });
}

Ros2::~Ros2()
{
    rclcpp::shutdown();
    publish_spin_thread_.join();
}

void Ros2::publish(const Eigen::Vector4d &target_pos)
{
    publish2nav_->send_data(target_pos);
}

} // namespace vision
