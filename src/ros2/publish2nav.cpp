#include "ros2/publish2nav.hpp"

#include <string>

namespace vision
{

Publish2Nav::Publish2Nav() : Node("auto_aim_target_pos_publisher")
{
    publisher_ = create_publisher<std_msgs::msg::String>("auto_aim_target_pos", 10);
}

Publish2Nav::~Publish2Nav() = default;

void Publish2Nav::start()
{
    rclcpp::spin(shared_from_this());
}

void Publish2Nav::send_data(const Eigen::Vector4d &target_pos)
{
    std_msgs::msg::String message;
    message.data = std::to_string(target_pos[0]) + "," + std::to_string(target_pos[1]) + "," +
                   std::to_string(target_pos[2]) + "," + std::to_string(target_pos[3]);
    publisher_->publish(message);
}

} // namespace vision
