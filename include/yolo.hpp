#pragma once

#include <deque>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>

#include "armor.hpp"

namespace vision
{

// 装甲板四关键点网络（TensorRT）：图像 → 装甲板像素角点，含己方颜色过滤
class Yolo
{
  public:
    explicit Yolo(const std::string &config_path);
    ~Yolo();

    Yolo(const Yolo &) = delete; // 持有显存与流，不许复制
    Yolo &operator=(const Yolo &) = delete;

    std::vector<Armor> detect(const cv::Mat &img); // 非 const：推理写内部缓冲

  private:
    void preprocess(const cv::Mat &img); // 等比缩放 + 归一化，直接写 host_in_
    std::vector<Armor> decode();

    // 白板（基地）只有当同一位置近 5 帧出现过敌方颜色才认
    struct EnemyPlate
    {
        int armor_id = 0;
        cv::Rect2d box;
    };
    bool white_confirmed(int armor_id, const cv::Rect2d &box) const;

    nvinfer1::IRuntime *runtime_ = nullptr;
    nvinfer1::ICudaEngine *engine_ = nullptr;
    nvinfer1::IExecutionContext *context_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::string input_name_;
    std::string output_name_;

    float *host_in_ = nullptr; // 页锁定输入，预处理直接写、拷完即复用
    float *host_out_ = nullptr;
    void *device_in_ = nullptr;
    void *device_out_ = nullptr;

    int input_w_ = 0;
    int input_h_ = 0;
    int output_rows_ = 0; // 21，每列一个候选
    int output_cols_ = 0; // 6300
    float scale_ = 1.0f;  // 原图 → 输入图的缩放比，decode 用它和 padding 还原坐标
    int pad_x_ = 0;
    int pad_y_ = 0;
    int origin_w_ = 0; // 本帧原图尺寸，角点越界判定用
    int origin_h_ = 0;

    float score_threshold_ = 0.5f;
    int my_color_ = 0; // 1 是我方蓝、0 是我方红，与 enemy_color 反着来

    cv::Mat letterboxed_;                          // 模型输入尺寸的 u8 中间图，复用缓冲
    cv::Mat resized_;                              // 需要 padding 时的缩放结果
    std::vector<cv::Mat> planes_{3};               // split 的三通道
    std::deque<std::vector<EnemyPlate>> history_;  // 最近 5 帧的敌方颜色结果
};

} // namespace vision
