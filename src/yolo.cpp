#include "yolo.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace
{

class Logger : public nvinfer1::ILogger
{
  public:
    void log(Severity severity, const char *message) noexcept override
    {
        if (severity <= Severity::kERROR)
            std::fprintf(stderr, "[TensorRT] %s\n", message);
    }
};

// 两个框的交并比，白板判定用
double iou(const cv::Rect2d &a, const cv::Rect2d &b)
{
    const cv::Rect2d overlap = a & b;
    const double area = overlap.area();
    return area > 0.0 ? area / (a.area() + b.area() - area) : 0.0;
}

} // namespace

namespace vision
{

Yolo::Yolo(const std::string &config_path)
{
    const YAML::Node yaml = YAML::LoadFile(config_path);  // 缺少配置项或类型错误会抛异常
    my_color_ = yaml["enemy_color"].as<std::string>() == "red" ? 1 : 0; // 敌方红则我方蓝
    score_threshold_ = yaml["score_threshold"].as<float>();

    const std::string model_path = yaml["model_path"].as<std::string>();
    std::ifstream file(model_path, std::ios::binary);
    if (!file)
        throw std::runtime_error("找不到 TensorRT 引擎: " + model_path);
    file.seekg(0, std::ios::end);
    std::vector<char> engine_data(file.tellg());
    file.seekg(0);
    file.read(engine_data.data(), engine_data.size());

    static Logger logger;
    runtime_ = nvinfer1::createInferRuntime(logger);
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size());
    context_ = engine_->createExecutionContext();

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) // 张量名不写死，按 I/O 模式认
    {
        const char *name = engine_->getIOTensorName(i);
        const nvinfer1::Dims dims = engine_->getTensorShape(name);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            input_name_ = name;
            input_h_ = dims.d[2];
            input_w_ = dims.d[3];
        }
        else
        {
            output_name_ = name;
            output_rows_ = dims.d[1];
            output_cols_ = dims.d[2];
        }
    }

    const size_t in_bytes = size_t(input_w_) * input_h_ * 3 * sizeof(float);
    const size_t out_bytes = size_t(output_rows_) * output_cols_ * sizeof(float);
    cudaMalloc(&device_in_, in_bytes);
    cudaMalloc(&device_out_, out_bytes);
    cudaMallocHost(reinterpret_cast<void **>(&host_in_), in_bytes);
    cudaMallocHost(reinterpret_cast<void **>(&host_out_), out_bytes);
    cudaStreamCreate(&stream_);
    context_->setTensorAddress(input_name_.c_str(), device_in_);
    context_->setTensorAddress(output_name_.c_str(), device_out_);

    letterboxed_ = cv::Mat(input_h_, input_w_, CV_8UC3);
    for (int i = 0; i < 5; ++i)
        history_.emplace_back(); // 前 5 帧没有历史，白板一律不认
}

Yolo::~Yolo()
{
    cudaStreamDestroy(stream_);
    cudaFreeHost(host_in_);
    cudaFreeHost(host_out_);
    cudaFree(device_in_);
    cudaFree(device_out_);
    delete context_;
    delete engine_;
    delete runtime_;
}

std::vector<Armor> Yolo::detect(const cv::Mat &img)
{
    preprocess(img);

    const size_t in_bytes = size_t(input_w_) * input_h_ * 3 * sizeof(float);
    const size_t out_bytes = size_t(output_rows_) * output_cols_ * sizeof(float);
    cudaMemcpyAsync(device_in_, host_in_, in_bytes, cudaMemcpyHostToDevice, stream_);
    context_->enqueueV3(stream_);
    cudaMemcpyAsync(host_out_, device_out_, out_bytes, cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    return decode();
}

// 等比缩放到输入尺寸并居中填充 124，再拆通道写成 NCHW 的 float，全程只写页锁定缓冲
void Yolo::preprocess(const cv::Mat &img)
{
    origin_w_ = img.cols;
    origin_h_ = img.rows;
    scale_ = std::min(float(input_h_) / img.rows, float(input_w_) / img.cols);
    const int width = std::min(input_w_, int(std::lround(img.cols * scale_)));
    const int height = std::min(input_h_, int(std::lround(img.rows * scale_)));

    if (width == input_w_ && height == input_h_) // 1440×1080 正好整除，不需要填充
    {
        pad_x_ = 0;
        pad_y_ = 0;
        cv::resize(img, letterboxed_, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
    }
    else
    {
        pad_x_ = (input_w_ - width) / 2;
        pad_y_ = (input_h_ - height) / 2;
        cv::resize(img, resized_, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
        cv::copyMakeBorder(resized_, letterboxed_, pad_y_, input_h_ - height - pad_y_, pad_x_,
                           input_w_ - width - pad_x_, cv::BORDER_CONSTANT,
                           cv::Scalar(124, 124, 124));
    }

    cv::split(letterboxed_, planes_);
    for (int channel = 0; channel < 3; ++channel)
    {
        const cv::Mat plane(input_h_, input_w_, CV_32F,
                            host_in_ + size_t(channel) * input_h_ * input_w_);
        planes_[2 - channel].convertTo(plane, CV_32F, 1 / 255.0); // BGR → RGB，同时归一到 NCHW
    }
}

std::vector<Armor> Yolo::decode()
{
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<cv::Point2f> points; // 每个候选 4 个点
    std::vector<int> classes;
    std::vector<int> colors;
    std::vector<cv::Point2f> quad(4);

    for (int i = 0; i < output_cols_; ++i)
    {
        const float *column = host_out_ + i; // 输出是 通道 × 候选，同一候选跨 6300 步
        const auto at = [this, column](int feature) {
            return column[size_t(feature) * output_cols_];
        };

        int class_id = 0;
        for (int c = 1; c < 9; ++c)
            if (at(4 + c) > at(4 + class_id))
                class_id = c;
        const float score = at(4 + class_id);
        if (score < score_threshold_)
            continue;

        int color_id = 0;
        for (int c = 1; c < 4; ++c)
            if (at(c) > at(color_id))
                color_id = c;
        if (color_id == 3 || color_id == 1 - my_color_) // 紫色不再识别；己方颜色过滤
            continue;

        for (int p = 0; p < 4; ++p)
        {
            quad[p].x = (at(13 + p * 2) - pad_x_) / scale_;
            quad[p].y = (at(13 + p * 2 + 1) - pad_y_) / scale_;
        }

        boxes.emplace_back(cv::boundingRect(cv::Mat(1, 4, CV_32FC2, quad.data())));
        points.insert(points.end(), quad.begin(), quad.end());
        scores.emplace_back(score);
        classes.emplace_back(class_id);
        colors.emplace_back(color_id);
    }

    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, scores, score_threshold_, 0.2f, kept);

    std::vector<Armor> armors;
    std::vector<EnemyPlate> enemy_plates;
    for (const int index : kept)
    {
        cv::Point2f *corner = &points[size_t(index) * 4];
        bool outside = false;
        for (int p = 0; p < 4; ++p)
            if (corner[p].x < 0 || corner[p].x > origin_w_ || corner[p].y < 0 ||
                corner[p].y > origin_h_)
                outside = true;
        if (outside) // 角点落在原图外，说明这个候选本身有问题
            continue;

        const cv::Rect2d box = cv::Rect2d(boxes[index]);
        if (colors[index] == 2 && !white_confirmed(classes[index], box))
            continue;

        if (colors[index] != 2)
            enemy_plates.push_back({classes[index], box});

        Armor armor;
        armor.corners = {corner[0], corner[3], corner[2], corner[1]}; // 模型给左上、左下、右下、右上
        armors.push_back(armor);
    }

    history_.pop_front();
    history_.push_back(enemy_plates);
    return armors;
}

bool Yolo::white_confirmed(int armor_id, const cv::Rect2d &box) const
{
    for (const std::vector<EnemyPlate> &frame : history_)
        for (const EnemyPlate &seen : frame)
            if (seen.armor_id == armor_id && iou(seen.box, box) > 0.3)
                return true;
    return false;
}

} // namespace vision
