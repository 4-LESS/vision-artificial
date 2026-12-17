#include "interfaces/i_depth_estimator.hpp"
#include "ort_env_singleton.hpp"

#include <onnxruntime_cxx_api.h>
#if __has_include(<nnapi_provider_factory.h>)
#include <nnapi_provider_factory.h>
#endif
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace robot_vision {

class DepthAnythingOnnx final : public IDepthEstimator {
public:
    DepthAnythingOnnx() = default;

    bool init(const std::string& model_path, const PipelineConfig& cfg) override {
        DepthModelConfig dcfg;
        dcfg.id = "default";
        dcfg.model_path = model_path;
        dcfg.input_width = cfg.depth_input_width;
        dcfg.input_height = cfg.depth_input_height;
        dcfg.norm_type = "imagenet";
        dcfg.num_threads = 4;
        dcfg.ort_fallback_threads = 1;
        dcfg.execution_provider = "xnnpack";
        return init(dcfg);
    }

    bool init(const DepthModelConfig& cfg) override {
        cfg_ = cfg;
        auto createSession = [&](bool use_xnnpack) -> bool {
            Ort::SessionOptions opts;
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.AddConfigEntry("session.intra_op.allow_spinning", "0");

            if (use_xnnpack) {
                opts.SetIntraOpNumThreads(std::max(1, cfg_.ort_fallback_threads));
                opts.AppendExecutionProvider(
                    "XNNPACK", {{"intra_op_num_threads", std::to_string(std::max(1, cfg_.num_threads))}});
            } else {
                opts.SetIntraOpNumThreads(std::max(1, cfg_.num_threads));
#if __has_include(<nnapi_provider_factory.h>)
                if (cfg_.execution_provider == "nnapi") {
                    OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, 0x001);
                }
#endif
            }
            session_ = std::make_unique<Ort::Session>(getSharedOrtEnv(), cfg_.model_path.c_str(), opts);
            auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            if (in_shape.size() >= 4) {
                if (in_shape[2] > 0) cfg_.input_height = static_cast<int>(in_shape[2]);
                if (in_shape[3] > 0) cfg_.input_width = static_cast<int>(in_shape[3]);
            }
            Ort::AllocatorWithDefaultOptions allocator;
            input_name_ = session_->GetInputNameAllocated(0, allocator).get();
            output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
            input_tensor_.resize(static_cast<size_t>(3) * cfg_.input_width * cfg_.input_height);
            return session_ != nullptr;
        };

        if (cfg_.execution_provider == "xnnpack") {
            try {
                if (createSession(true)) return true;
            } catch (...) {
                session_.reset();
            }
        }
        try {
            return createSession(false);
        } catch (...) {
            session_.reset();
            return false;
        }
    }

    cv::Mat estimate(const cv::Mat& bgr_frame) override {
        if (!session_ || bgr_frame.empty()) return {};

        const int in_w = cfg_.input_width;
        const int in_h = cfg_.input_height;
        const size_t needed = static_cast<size_t>(3) * in_h * in_w;
        if (input_tensor_.size() != needed) input_tensor_.resize(needed);

        cv::resize(bgr_frame, resized_, cv::Size(in_w, in_h));
        cv::cvtColor(resized_, rgb_, cv::COLOR_BGR2RGB);
        rgb_.convertTo(float_img_, CV_32FC3, 1.0 / 255.0);

        const bool use_imagenet = (cfg_.norm_type != "zero_one");
        constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
        constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};

        for (int y = 0; y < in_h; ++y) {
            const cv::Vec3f* row = float_img_.ptr<cv::Vec3f>(y);
            for (int x = 0; x < in_w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const float v = row[x][c];
                    input_tensor_[c * in_h * in_w + y * in_w + x] =
                        use_imagenet ? ((v - mean[c]) / stdv[c]) : v;
                }
            }
        }

        std::array<int64_t, 4> input_shape{1, 3, in_h, in_w};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_val = Ort::Value::CreateTensor<float>(
            mem_info, input_tensor_.data(), input_tensor_.size(), input_shape.data(), input_shape.size());

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};

        auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input_val, 1, out_names, 1);
        auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        int out_h = 0;
        int out_w = 0;
        if (out_shape.size() == 3) {
            out_h = static_cast<int>(out_shape[1]);
            out_w = static_cast<int>(out_shape[2]);
        } else if (out_shape.size() == 4) {
            out_h = static_cast<int>(out_shape[2]);
            out_w = static_cast<int>(out_shape[3]);
        }
        if (out_h <= 0 || out_w <= 0) return {};

        const float* depth_data = outputs[0].GetTensorData<float>();
        return cv::Mat(out_h, out_w, CV_32FC1, const_cast<float*>(depth_data)).clone();
    }

private:
    std::unique_ptr<Ort::Session> session_;
    DepthModelConfig cfg_;
    std::string input_name_;
    std::string output_name_;
    std::vector<float> input_tensor_;
    cv::Mat resized_, rgb_, float_img_;
};

std::unique_ptr<IDepthEstimator> createDepthAnythingOnnx() {
    return std::make_unique<DepthAnythingOnnx>();
}

} // namespace robot_vision
