#include "interfaces/i_depth_estimator.hpp"

#include <onnxruntime_cxx_api.h>
#if __has_include(<nnapi_provider_factory.h>)
#include <nnapi_provider_factory.h>
#endif
#include <opencv2/imgproc.hpp>
#include <array>
#include <memory>
#include <vector>

namespace robot_vision {

class DepthAnythingOnnx final : public IDepthEstimator {
public:
    DepthAnythingOnnx() : env_(ORT_LOGGING_LEVEL_WARNING, "DepthEstimator") {}

    bool init(const std::string& model_path, const PipelineConfig& cfg) override {
        cfg_ = cfg;
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        try {
            session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
        } catch (...) {
            return false;
        }
        return session_ != nullptr;
    }

    cv::Mat estimate(const cv::Mat& bgr_frame) override {
        if (!session_ || bgr_frame.empty()) return {};

        const int in_w = cfg_.depth_input_width;
        const int in_h = cfg_.depth_input_height;
        cv::Mat resized, rgb, float_img;
        cv::resize(bgr_frame, resized, cv::Size(in_w, in_h));
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

        constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
        constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};

        std::vector<float> input_tensor(3 * in_h * in_w);
        for (int y = 0; y < in_h; ++y) {
            const cv::Vec3f* row = float_img.ptr<cv::Vec3f>(y);
            for (int x = 0; x < in_w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    input_tensor[c * in_h * in_w + y * in_w + x] = (row[x][c] - mean[c]) / stdv[c];
                }
            }
        }

        std::array<int64_t, 4> input_shape{1, 3, in_h, in_w};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_val = Ort::Value::CreateTensor<float>(
            mem_info, input_tensor.data(), input_tensor.size(), input_shape.data(), input_shape.size());

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name = session_->GetInputNameAllocated(0, allocator);
        auto out_name = session_->GetOutputNameAllocated(0, allocator);
        const char* in_names[] = {in_name.get()};
        const char* out_names[] = {out_name.get()};

        auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input_val, 1, out_names, 1);
        const float* depth_data = outputs[0].GetTensorData<float>();
        cv::Mat raw_depth(in_h, in_w, CV_32FC1, const_cast<float*>(depth_data));

        cv::Mat full_depth;
        cv::resize(raw_depth, full_depth, bgr_frame.size(), 0, 0, cv::INTER_LINEAR);
        return full_depth;
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    PipelineConfig cfg_;
};

std::unique_ptr<IDepthEstimator> createDepthAnythingOnnx() {
    return std::make_unique<DepthAnythingOnnx>();
}

} // namespace robot_vision
