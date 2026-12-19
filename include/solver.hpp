#pragma once

#include <array>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "armor.hpp"

namespace vision
{

// 解算：像素角点 + 云台姿态 → 局部世界系坐标 + 板面朝向
// world 以小 yaw 零位为基准，随大 yaw 转动。姿态补偿使用小 yaw 和 pitch。
// 云台系：x 右、y 下、z 前（右手系，与相机系同构，对准时手眼为单位阵）
// 角度：yaw = atan2(x, z) 正为向右；pitch = -asin(y / |p|) 正为向上
// 方向向量 = (sin yaw·cos pitch, -sin pitch, cos yaw·cos pitch)
class Solver
{
  public:
    explicit Solver(const std::string &config_path);

    void set_attitude(double yaw, double pitch); // 曝光时刻的小 yaw 和 pitch，rad

    void solve(Armor &armor) const; // 成功填六自由度位姿与四维观测协方差，失败清除 solved

    // 跟踪结果只有 yaw，按标称倾角和零 roll 投影
    std::array<cv::Point2f, 4> project(const Eigen::Vector3d &xyz, double yaw) const;

    // 保留原矩阵接口：rotation 作用于已带标称倾角的模型
    std::array<cv::Point2f, 4> project(const Eigen::Vector3d &xyz,
                                       const Eigen::Matrix3d &rotation) const;

    // 完整板面姿态，pitch 为绝对仰角，内部不再叠加标称倾角
    std::array<cv::Point2f, 4> project(const Eigen::Vector3d &xyz, double yaw, double pitch,
                                       double roll) const;

    // 按解算出的完整位姿重建四角，返回最大像素偏差
    double reproj_error(const Armor &armor) const;

  private:
    using Pose = Eigen::Matrix<double, 6, 1>; // 世界系 [x,y,z,yaw,pitch,roll]
    using Residual = Eigen::Matrix<double, 8, 1>;
    using Jacobian = Eigen::Matrix<double, 8, 6>;
    struct Fit
    {
        Pose pose;
        double max_error;
        double cost; // 四个角点的像素残差平方和
        Eigen::Matrix4d covariance; // 边缘化 pitch、roll 后的观测协方差
    };

    bool linearize(const Armor &armor, const Pose &pose, Residual &residual, Jacobian &J) const;
    bool refine(const Armor &armor, Fit &fit) const;
    bool prefer(const Fit &candidate, const Fit &best) const;
    std::vector<cv::Point2d> project_points(const Eigen::Vector3d &xyz,
                                            const Eigen::Matrix3d &rotation,
                                            cv::Mat *jacobian) const;

    double nominal_pitch_; // 安装倾角只给双解选择与跟踪可视化使用，rad
    double pitch_sigma_;   // 选解时的俯仰先验标准差，rad
    double corner_sigma_; // 单个像素分量的测量标准差，px
    double max_error_;    // 最差角点允许的重投影误差，px
    cv::Mat camera_matrix_;          // 3×3 内参，像素
    cv::Mat distort_coeffs_;         // k1 k2 p1 p2 k3
    std::vector<cv::Point3d> model_; // 装甲板四角，单位 m，左上 右上 右下 左下

    Eigen::Matrix3d R_camera2gimbal_ = Eigen::Matrix3d::Identity(); // 相机 → 云台
    Eigen::Vector3d t_camera2gimbal_ = Eigen::Vector3d::Zero();     // 光心相对 pitch 轴，m
    Eigen::Vector3d t_pitch_axis_ = Eigen::Vector3d::Zero();        // yaw 轴 → pitch 轴，m

    Eigen::Isometry3d camera_to_world_ = Eigen::Isometry3d::Identity(); // 当前帧的完整手眼变换
};

} // namespace vision
