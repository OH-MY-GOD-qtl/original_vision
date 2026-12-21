#pragma once

namespace vision
{

// 云台指令：局部世界系中的目标角度（rad）与弹道距离（m）
struct Command
{
    double yaw = 0.0;       // 相对小 yaw 零位的目标角，正为向右
    double pitch = 0.0;     // 目标俯仰角，正为向上
    double distance = 0.0;  // 枪口到重力修正后瞄准点的直线距离，m
    double flight = 0.0;    // 弹丸飞行时间，s
    double armor_yaw = 0.0; // 弹着时被瞄那块板的朝向，只给可视化用
    double miss = 0.0;      // 云台当前方向与指令的横向偏差，m，开火门的判据
    double aim_s = 0.0;     // 连续对准已持续多久，s

    // 前馈：云台关节角速度与角加速度
    double yaw_vel = 0.0;
    double yaw_acc = 0.0;
    double pitch_vel = 0.0;
    double pitch_acc = 0.0;

    bool shoot = false;    // 是否开火
    bool is_empty = false; // 目标为空（丢失目标）
    bool control = true;   // 视觉是否接管云台；归零完成后置 false，对应 mode 0
};

} // namespace vision
