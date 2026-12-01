#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "armor.hpp"
#include "network_deployment_interface.hpp"

namespace vision
{

// 网络检测：图像 → 装甲板像素角点，含己方颜色过滤，不做解算
class Yolo
{
  public:
    explicit Yolo(const std::string &config_path);
    ~Yolo();

    std::vector<Armor> detect(const cv::Mat &img); // 非 const：推理写内部缓冲

  private:
    std::unique_ptr<ArmorModel> model_;
    int my_color_; // 部署库 1 是我方蓝、0 是我方红，与 enemy_color 反着来
};

} // namespace vision
