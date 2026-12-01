#include "yolo.hpp"

#include <yaml-cpp/yaml.h>

namespace
{

// 网络给左上、左下、右下、右上，Armor 要左上、右上、右下、左下
std::vector<vision::Armor> to_armors(const std::vector<NetArmorResult> &results)
{
    std::vector<vision::Armor> armors;
    armors.reserve(results.size());
    for (const NetArmorResult &result : results)
    {
        vision::Armor armor;
        armor.corners = {cv::Point2f(result.points[0]), cv::Point2f(result.points[3]),
                         cv::Point2f(result.points[2]), cv::Point2f(result.points[1])};
        armors.push_back(armor);
    }
    return armors;
}

} // namespace

namespace vision
{

Yolo::Yolo(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);  // 缺少配置项或类型错误会抛异常
    my_color_ = yaml["enemy_color"].as<std::string>() == "red" ? 1 : 0; // 敌方红则我方蓝
    model_ = std::make_unique<ArmorModel>(yaml["model_path"].as<std::string>(), "sync",
                                          yaml["model_deploy"].as<std::string>(),
                                          yaml["model_device"].as<std::string>(),
                                          yaml["score_threshold"].as<float>());
}

Yolo::~Yolo() = default;

std::vector<Armor> Yolo::detect(const cv::Mat &img)
{
    return to_armors(model_->netProcess(img, my_color_));
}

} // namespace vision
