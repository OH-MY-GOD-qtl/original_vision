// 标定：固定棋盘格、底盘和大 yaw，只转小 yaw 和 pitch，解手眼与两轴公垂线偏置
// 用法：./build/calibration/handeye_calib configs/auto_aim.yaml configs/calibration.yaml
// 只读串口，不发指令；云台用遥控或电控调试口摆姿势
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "angle.hpp"
#include "camera.hpp"
#include "chessboard.hpp"
#include "gimbal.hpp"

namespace
{

using vision::deg2rad;
using vision::rad2deg;

constexpr int min_shots = 4;                 // 2 组只能解旋转，3 组才够 7 个未知量，留一组余量
constexpr double min_pair_rad = 0.02;        // 相对转角小于这个值，转轴方向不可信
constexpr double duplicate_tol_rad = deg2rad; // 同一姿势重复采的容差，1°
constexpr double min_axis_range_deg = 5.0;   // yaw / pitch 至少要动这么多
constexpr double min_roll_separation = 0.05; // roll 可观测度下限 σ2/σ1

struct Shot
{
    double yaw = 0.0;   // 采集时刻的云台姿态，rad
    double pitch = 0.0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // 棋盘格 → 相机
    Eigen::Vector3d t = Eigen::Vector3d::Zero();     // 棋盘格原点在相机系，m
    std::vector<cv::Point2f> pixels;                 // 检测角点，只用来算重投影
};

struct Handeye
{
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // 相机 → 俯仰系
    Eigen::Vector3d t = Eigen::Vector3d::Zero();     // 光心相对 pitch 轴垂足，m
    double axis_z = 0.0;                             // yaw 轴 → pitch 轴的公垂线偏置，m
};

struct BoardPose
{
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // 棋盘格在世界的朝向
    Eigen::Vector3d t = Eigen::Vector3d::Zero();     // 棋盘格原点在世界的位置，m
};

// 棋盘格内角点坐标，z=0 平面，单位 m
std::vector<cv::Point3f> board_points(const cv::Size &pattern, double square_m)
{
    std::vector<cv::Point3f> points;
    for (int row = 0; row < pattern.height; ++row)
        for (int col = 0; col < pattern.width; ++col)
            points.emplace_back(static_cast<float>(col * square_m),
                                static_cast<float>(row * square_m), 0.0f);
    return points;
}

// 俯仰系 → 世界系，与 Solver 的姿态模型同一份
Eigen::Matrix3d pitch_to_world(double yaw, double pitch)
{
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix() *
           Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()).toRotationMatrix();
}

// 公垂线方向：yaw 轴零位下沿 +z，长度就是两轴偏置
Eigen::Vector3d axis_in_world(double yaw, double z)
{
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()) * Eigen::Vector3d(0, 0, z);
}

// cv 行优先、Eigen 列优先，必须逐元素搬，直接 Map 会静默转置
Eigen::Matrix3d to_eigen(const cv::Mat &R)
{
    Eigen::Matrix3d out;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            out(row, col) = R.at<double>(row, col);
    return out;
}

// 相对转动满足 A·X = X·B，所以 X 把 B 的转轴映到 A 的转轴；全配对堆起来是 Wahba 问题
Eigen::Matrix3d solve_rotation(const std::vector<Shot> &shots, double &separation)
{
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < shots.size(); ++i)
        for (size_t j = i + 1; j < shots.size(); ++j)
        {
            const Eigen::AngleAxisd a(pitch_to_world(shots[j].yaw, shots[j].pitch).transpose() *
                                      pitch_to_world(shots[i].yaw, shots[i].pitch));
            const Eigen::AngleAxisd b(shots[j].R * shots[i].R.transpose());
            if (a.angle() < min_pair_rad) // 转角太小，转轴方向不可信
                continue;
            H += a.axis() * b.axis().transpose();
        }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    // σ2/σ1 接近 0 说明所有转轴共线（只动了一个轴），roll 解不出来
    separation = svd.singularValues()(1) / svd.singularValues()(0);
    const double sign = svd.matrixU().determinant() * svd.matrixV().determinant(); // 反射修正
    return svd.matrixU() * Eigen::Vector3d(1.0, 1.0, sign).asDiagonal() *
           svd.matrixV().transpose();
}

// 公垂线同时垂直于两轴，t_axis 只有 z；x/y 是不可观测的滑动，固定为 0
Handeye solve_handeye(const std::vector<Shot> &shots, double &separation)
{
    Handeye h;
    h.R = solve_rotation(shots, separation);

    const int n = static_cast<int>(shots.size());
    Eigen::MatrixXd M(3 * n, 7);
    Eigen::VectorXd b(3 * n);
    for (int i = 0; i < n; ++i)
    {
        const Eigen::Matrix3d A = pitch_to_world(shots[i].yaw, shots[i].pitch);
        M.block<3, 3>(3 * i, 0) = A;                            // t_cp
        M.block<3, 1>(3 * i, 3) = axis_in_world(shots[i].yaw, 1.0); // t_axis 的 z
        M.block<3, 3>(3 * i, 4) = -Eigen::Matrix3d::Identity(); // 棋盘格原点世界坐标
        b.segment<3>(3 * i) = -A * h.R * shots[i].t;
    }

    const Eigen::VectorXd u = M.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
    h.t = u.head<3>();
    h.axis_z = u(3);
    return h;
}

BoardPose board_in_world(const Shot &shot, const Handeye &h)
{
    const Eigen::Matrix3d A = pitch_to_world(shot.yaw, shot.pitch);
    return {A * h.R * shot.R, A * (h.R * shot.t + h.t) + axis_in_world(shot.yaw, h.axis_z)};
}

// 棋盘格世界位姿 → 该姿态下的像素角点，与 Solver::project 的逆链一致
std::vector<cv::Point2f> project_board(const std::vector<cv::Point3f> &board,
                                       const BoardPose &pose, const Shot &shot, const Handeye &h,
                                       const cv::Mat &camera_matrix, const cv::Mat &distort)
{
    const Eigen::Matrix3d A = pitch_to_world(shot.yaw, shot.pitch);
    const Eigen::Vector3d axis = axis_in_world(shot.yaw, h.axis_z);

    std::vector<cv::Point3f> camera;
    for (const auto &p : board)
    {
        const Eigen::Vector3d world = pose.R * Eigen::Vector3d(p.x, p.y, p.z) + pose.t;
        const Eigen::Vector3d pc = h.R.transpose() * (A.transpose() * (world - axis) - h.t);
        camera.emplace_back(static_cast<float>(pc.x()), static_cast<float>(pc.y()),
                            static_cast<float>(pc.z()));
    }

    std::vector<cv::Point2f> pixels;
    const cv::Vec3d zero(0, 0, 0); // 点已在相机系，旋转平移都填 0
    cv::projectPoints(camera, zero, zero, camera_matrix, distort, pixels);
    return pixels;
}

// 平均静止棋盘格：旋转矩阵逐元素平均后用 SVD 投回 SO(3)
BoardPose board_mean(const std::vector<Shot> &shots, const Handeye &h)
{
    BoardPose mean;
    mean.R = Eigen::Matrix3d::Zero();
    for (const auto &shot : shots)
    {
        const BoardPose pose = board_in_world(shot, h);
        mean.R += pose.R;
        mean.t += pose.t;
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(mean.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    mean.R = svd.matrixU() * svd.matrixV().transpose();
    mean.t /= static_cast<double>(shots.size());
    return mean;
}

// Solver 的参数化 R = Ry(yaw)·Rx(pitch)·Rz(roll) 反解成三个角，rad
Eigen::Vector3d euler_of(const Eigen::Matrix3d &R)
{
    return {std::atan2(R(0, 2), R(2, 2)), std::asin(-R(1, 2)), std::atan2(R(1, 0), R(1, 1))};
}

// 同一姿势重复采会把权重全压在一个角度上
bool repeated_pose(const std::vector<Shot> &shots, double yaw, double pitch)
{
    for (const auto &s : shots)
        if (std::abs(std::remainder(yaw - s.yaw, 2.0 * vision::pi)) < duplicate_tol_rad &&
            std::abs(pitch - s.pitch) < duplicate_tol_rad)
            return true;
    return false;
}

// 一帧的 PnP 与 Shot 构造；解不出来或板在相机后方就返回空
std::optional<Shot> make_shot(const std::vector<cv::Point3f> &board,
                              const std::vector<cv::Point2f> &corners,
                              const cv::Mat &camera_matrix, const cv::Mat &distort,
                              const vision::Gimbal::Attitude &attitude)
{
    cv::Mat rvec, tvec;
    const bool solved = cv::solvePnP(board, corners, camera_matrix, distort, rvec, tvec, false,
                                     cv::SOLVEPNP_IPPE) &&
                        tvec.at<double>(2) > 0.0; // 棋盘格必须在相机前方
    if (!solved)
        return std::nullopt;
    cv::solvePnPRefineLM(board, corners, camera_matrix, distort, rvec, tvec); // 平面板再收一次

    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);
    Shot shot;
    shot.yaw = attitude.yaw;
    shot.pitch = attitude.pitch;
    shot.R = to_eigen(R_cv);
    shot.t = Eigen::Vector3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    shot.pixels = corners;
    return shot;
}

std::vector<Shot> capture_shots(const std::string &config_path, const cv::Mat &camera_matrix,
                                const cv::Mat &distort, const cv::Size &pattern,
                                const std::vector<cv::Point3f> &board)
{
    vision::Camera camera(config_path);
    vision::Gimbal gimbal(config_path);

    const std::string win = "handeye_calib: s 采集, d 撤销, q 解算退出";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, 960, 720);

    using namespace std::chrono_literals;
    calibration::ChessboardPreview preview(pattern, win);
    std::vector<Shot> shots;
    vision::Frame frame;
    std::future<std::optional<Shot>> pending;
    const char *status = "";
    const auto finish = [&]
    {
        auto shot = pending.get();
        if (!shot)
        {
            status = "not saved";
            std::printf("棋盘检测或 PnP 失败，跳过\n");
            return;
        }
        shots.push_back(std::move(*shot));
        status = "saved";
        std::printf("[%zu] yaw %+.1f  pitch %+.1f\n", shots.size(), shots.back().yaw * rad2deg,
                    shots.back().pitch * rad2deg);
    };

    while (true)
    {
        camera.read(frame);
        gimbal.read();
        const auto attitude = gimbal.attitude_at(frame.timestamp);
        if (pending.valid() && pending.wait_for(0ms) == std::future_status::ready)
            finish();

        cv::Mat view = frame.img.clone();
        const bool found = preview.draw(view);
        const auto text =
            cv::format("yaw %+.1f  pitch %+.1f  shots %zu  %s", attitude.yaw * rad2deg,
                       attitude.pitch * rad2deg, shots.size(), status);
        cv::putText(view, text, {20, 50}, cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    found ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 2);
        cv::imshow(win, view);

        const int key = cv::waitKey(1);
        if (key == 'q')
            break;
        if (pending.valid())
            continue; // checking 期间不重复采样或撤销上一组
        if (key == 'd' && !shots.empty())
        {
            shots.pop_back();
            status = "removed";
            std::printf("撤销一组，剩 %zu 组\n", shots.size());
            continue;
        }
        if (key != 's' || preview.selecting())
            continue;
        if (attitude.sample_gap_s < 0)
        {
            status = "no pose";
            continue;
        }
        if (repeated_pose(shots, attitude.yaw, attitude.pitch))
        {
            status = "duplicate";
            std::printf("这个姿势已采过，换个角度\n");
            continue;
        }

        // 原图和曝光中点姿态一同按值交给后台，主线程继续读相机和串口。
        status = "checking";
        pending = std::async(std::launch::async,
                             [image = frame.img.clone(), roi = preview.roi(), attitude, pattern,
                              &board, &camera_matrix, &distort]() -> std::optional<Shot>
                             {
                                 auto corners = calibration::find_corners(image, pattern, roi);
                                 if (corners.empty())
                                     return std::nullopt;
                                 return make_shot(board, corners, camera_matrix, distort, attitude);
                             });
    }
    if (pending.valid())
        finish();
    return shots;
}

void report(const std::vector<Shot> &shots, const std::vector<cv::Point3f> &board,
            const cv::Mat &camera_matrix, const cv::Mat &distort)
{
    double separation = 0.0;
    const Handeye h = solve_handeye(shots, separation);
    const BoardPose mean = board_mean(shots, h);

    std::printf("\n #   yaw°   pitch°   repr_mean  repr_max\n");
    double err_sum = 0.0;
    double err_max = 0.0;
    double yaw_min = 1e9, yaw_max = -1e9, pitch_min = 1e9, pitch_max = -1e9;
    for (size_t i = 0; i < shots.size(); ++i)
    {
        const auto pixels = project_board(board, mean, shots[i], h, camera_matrix, distort);
        double sum = 0.0;
        double worst = 0.0;
        for (size_t j = 0; j < pixels.size(); ++j)
        {
            const double e = cv::norm(pixels[j] - shots[i].pixels[j]);
            sum += e;
            worst = std::max(worst, e);
        }
        const double average = sum / static_cast<double>(pixels.size());
        std::printf("%2zu  %+6.1f  %+6.1f   %8.3f   %8.3f\n", i + 1, shots[i].yaw * rad2deg,
                    shots[i].pitch * rad2deg, average, worst);
        err_sum += average;
        err_max = std::max(err_max, worst);
        yaw_min = std::min(yaw_min, shots[i].yaw);
        yaw_max = std::max(yaw_max, shots[i].yaw);
        pitch_min = std::min(pitch_min, shots[i].pitch);
        pitch_max = std::max(pitch_max, shots[i].pitch);
    }

    const double yaw_range = (yaw_max - yaw_min) * rad2deg;
    const double pitch_range = (pitch_max - pitch_min) * rad2deg;
    std::printf("\n姿态范围 yaw %.1f°  pitch %.1f°；roll 分离度 %.2f（< %.2f 说明 pitch 太少了）\n",
                yaw_range, pitch_range, separation, min_roll_separation);
    if (yaw_range < min_axis_range_deg || pitch_range < min_axis_range_deg)
        std::printf("警告：yaw 与 pitch 都要动至少 %.1f°，否则 roll / 俯仰轴偏置解不出来\n",
                    min_axis_range_deg);
    std::printf("重投影误差：平均 %.3fpx，最大 %.3fpx（< 1px 干净，> 3px 数据或模型有问题）\n",
                err_sum / static_cast<double>(shots.size()), err_max);

    const Eigen::Vector3d angles = euler_of(h.R);
    std::printf("\n# 复制到 auto_aim.yaml\n");
    std::printf("handeye_yaw_deg: %.4f\n", angles.x() * rad2deg);
    std::printf("handeye_pitch_deg: %.4f\n", angles.y() * rad2deg);
    std::printf("handeye_roll_deg: %.4f\n", angles.z() * rad2deg);
    std::printf("handeye_offset_mm: [%.3f, %.3f, %.3f]\n", h.t.x() * 1000.0, h.t.y() * 1000.0,
                h.t.z() * 1000.0);
    std::printf("pitch_axis_offset_mm: [0.0, 0.0, %.3f]\n", h.axis_z * 1000.0);
}

} // namespace

int main(int, char *argv[])
{
    const std::string config_path = argv[1];
    const std::string board_path = argv[2];

    const YAML::Node yaml = YAML::LoadFile(config_path);
    auto k = yaml["camera_matrix"].as<std::vector<double>>();
    auto d = yaml["distort_coeffs"].as<std::vector<double>>();
    const cv::Mat camera_matrix(3, 3, CV_64F, k.data());
    const cv::Mat distort(1, static_cast<int>(d.size()), CV_64F, d.data());
    if (yaml["com_port"].as<std::string>().empty())
        std::printf("com_port 为空：云台姿态恒为 0，标定需要接串口\n");

    const YAML::Node calib = YAML::LoadFile(board_path);
    const cv::Size pattern(calib["pattern_cols"].as<int>(), calib["pattern_rows"].as<int>());
    const auto board = board_points(pattern, calib["square_mm"].as<double>() / 1000.0);

    const auto shots = capture_shots(config_path, camera_matrix, distort, pattern, board);
    if (shots.size() < min_shots)
    {
        std::printf("至少 %d 组姿势，且 yaw 与 pitch 都要动；现在只有 %zu 组\n", min_shots,
                    shots.size());
        return 1;
    }

    report(shots, board, camera_matrix, distort);
    return 0;
}
