#pragma once

#include <array>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "armor.hpp"

namespace vision
{

// 解算：像素角点 + 云台姿态 → 世界系坐标 + 板面朝向
// 云台系：x 右、y 下、z 前（右手系，与相机系同构，对准时手眼为单位阵）
// 角度：yaw = atan2(x, z) 正为向右；pitch = -asin(y / |p|) 正为向上
// 方向向量 = (sin yaw·cos pitch, -sin pitch, cos yaw·cos pitch)
class Solver
{
  public:
    explicit Solver(const std::string &config_path);

    void set_attitude(double yaw, double pitch); // 曝光时刻云台的世界 yaw / pitch，rad

    void solve(Armor &armor) const; // 成功填 xyz、板面 yaw 与协方差，失败清除 solved

    // 世界系 → 像素：把装甲板四角按 yaw 转到实际朝向再投回图像，与优化共用同一投影
    std::array<cv::Point2f, 4> project(const Eigen::Vector3d &xyz, double yaw) const;

    // 同上，但直接给模型系 → 世界系的旋转，用于带上完整姿态（含 roll 与额外 pitch）
    std::array<cv::Point2f, 4> project(const Eigen::Vector3d &xyz,
                                       const Eigen::Matrix3d &rotation) const;

    // 解算结果按 yaw 重建回去，与检测角点的最大像素偏差，只给测试工具观察
    double reproj_error(const Armor &armor) const;

  private:
    // 模型已含安装倾角，状态只保留世界系板心与绕竖直轴的转角
    bool initial_pose(const Armor &armor, Eigen::Vector4d &state) const;
    bool refine(const Armor &armor, Eigen::Vector4d &state, Eigen::Matrix4d &covariance) const;
    std::vector<cv::Point2d> project_points(const Eigen::Vector3d &xyz,
                                            const Eigen::Matrix3d &rotation,
                                            cv::Mat *jacobian) const;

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
