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

// 四点必须构成凸四边形：面积不为零，且四个内角叉积与绕向同号；自交或共线会让 PnP 解出无意义位姿
bool is_convex_quad(const cv::Point2f *quad)
{
    float area2 = 0.0f; // 鞋带公式的两倍面积，符号就是绕向
    for (int p = 0; p < 4; ++p)
        area2 += quad[p].x * quad[(p + 1) % 4].y - quad[(p + 1) % 4].x * quad[p].y;
    if (std::abs(area2) < 2.0f) // 面积 ≥ 1 px²，四点共线或重合直接丢
        return false;

    for (int p = 0; p < 4; ++p)
    {
        const cv::Point2f a = quad[(p + 1) % 4] - quad[p];
        const cv::Point2f b = quad[(p + 2) % 4] - quad[(p + 1) % 4];
        if ((a.x * b.y - a.y * b.x) * area2 <= 0.0f) // 叉积与绕向反号 = 凹或自交
            return false;
    }
    return true;
}

// 初始化阶段用：CUDA 调用失败时抛出具体错误码含义
void check_cuda(cudaError_t err, const char *what)
{
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + " 失败: " + cudaGetErrorString(err));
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
    if (!runtime_)
        throw std::runtime_error("创建 TensorRT runtime 失败");
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size());
    if (!engine_)
        throw std::runtime_error("TensorRT 引擎反序列化失败（架构或版本不匹配）: " + model_path);
    context_ = engine_->createExecutionContext();
    if (!context_)
        throw std::runtime_error("创建 TensorRT 执行上下文失败");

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
    if (output_rows_ != 21) // decode 按 4 颜色 + 9 类别 + 8 角点解，布局变了要同步改
        throw std::runtime_error("引擎输出特征数不是 21，decode 解不了");

    const size_t in_bytes = size_t(input_w_) * input_h_ * 3 * sizeof(float);
    const size_t out_bytes = size_t(output_rows_) * output_cols_ * sizeof(float);
    check_cuda(cudaMalloc(&device_in_, in_bytes), "cudaMalloc");
    check_cuda(cudaMalloc(&device_out_, out_bytes), "cudaMalloc");
    check_cuda(cudaMallocHost(reinterpret_cast<void **>(&host_in_), in_bytes), "cudaMallocHost");
    check_cuda(cudaMallocHost(reinterpret_cast<void **>(&host_out_), out_bytes), "cudaMallocHost");
    check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    context_->setTensorAddress(input_name_.c_str(), device_in_);
    context_->setTensorAddress(output_name_.c_str(), device_out_);

    letterboxed_ = cv::Mat(input_h_, input_w_, CV_8UC3);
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
    std::vector<int> units; // 与 boxes/scores 平行的模型类别序号
    std::vector<cv::Point2f> points; // 每个候选 4 个点
    std::vector<cv::Point2f> quad(4);

    // 输出布局：每列一个候选，21 个特征 = 0~3 颜色 + 4~12 类别 + 13~20 四角点的 x/y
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
        units.emplace_back(class_id);
    }

    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, scores, score_threshold_, 0.2f, kept);

    std::vector<Armor> armors;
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

        Armor armor;
        armor.corners = {corner[0], corner[3], corner[2], corner[1]}; // 模型给左上、左下、右下、右上
        if (!is_convex_quad(armor.corners.data())) // 退化的四边形交给 PnP 只会解出垃圾位姿
            continue;

        armor.unit = units[size_t(index)]; // 模型类别序号，0 起，语义见训练定义
        armors.push_back(armor);
    }

    return armors;
}

} // namespace vision
