#include "interfaces/i_detector.hpp"
#include "ort_env_singleton.hpp"

#include <onnxruntime_cxx_api.h>
#if __has_include(<nnapi_provider_factory.h>)
#include <nnapi_provider_factory.h>
#endif
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace robot_vision {

class YoloOnnxDetector final : public IDetector {
public:
    YoloOnnxDetector() = default;

    bool init(const std::string& model_path, const PipelineConfig& cfg) override {
        cfg_ = cfg;
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, cfg_.yolo_num_threads));
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.use_device_allocator_for_initializers", "1");
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
#if __has_include(<nnapi_provider_factory.h>)
        if (cfg_.yolo_execution_provider == "nnapi") {
            OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, 0x001);
        }
#endif
        try {
            session_ = std::make_unique<Ort::Session>(getSharedOrtEnv(), model_path.c_str(), opts);
            Ort::AllocatorWithDefaultOptions allocator;
            input_name_ = session_->GetInputNameAllocated(0, allocator).get();
            output_name_ = session_->GetOutputNameAllocated(0, allocator).get();
            input_tensor_.resize(static_cast<size_t>(3) * cfg_.yolo_input_width * cfg_.yolo_input_height);
        } catch (...) {
            session_.reset();
            return false;
        }
        return session_ != nullptr;
    }

    std::vector<PersonDetection> detect(const cv::Mat& bgr_frame) override {
        if (!session_ || bgr_frame.empty()) return {};

        const int in_w = cfg_.yolo_input_width;
        const int in_h = cfg_.yolo_input_height;
        const size_t needed = static_cast<size_t>(3) * in_h * in_w;
        if (input_tensor_.size() != needed) input_tensor_.resize(needed);

        cv::resize(bgr_frame, resized_, cv::Size(in_w, in_h));
        cv::cvtColor(resized_, rgb_, cv::COLOR_BGR2RGB);
        rgb_.convertTo(float_img_, CV_32FC3, 1.0 / 255.0);

        std::vector<cv::Mat> chw(3);
        for (int c = 0; c < 3; ++c) {
            chw[c] = cv::Mat(in_h, in_w, CV_32FC1, input_tensor_.data() + c * in_h * in_w);
        }
        cv::split(float_img_, chw);

        std::array<int64_t, 4> input_shape{1, 3, in_h, in_w};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_val = Ort::Value::CreateTensor<float>(
            mem_info, input_tensor_.data(), input_tensor_.size(), input_shape.data(), input_shape.size());

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input_val, 1, out_names, 1);

        const float* data = outputs[0].GetTensorData<float>();
        auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 3) return {};

        const int channels = static_cast<int>(shape[1]);
        const int num_boxes = static_cast<int>(shape[2]);
        const int cls_idx = 4 + cfg_.yolo_person_class_id;
        if (channels <= cls_idx) return {};

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        for (int i = 0; i < num_boxes; ++i) {
            const float conf = data[cls_idx * num_boxes + i];
            if (conf < cfg_.yolo_conf_threshold) continue;
            const float cx = data[0 * num_boxes + i];
            const float cy = data[1 * num_boxes + i];
            const float w = data[2 * num_boxes + i];
            const float h = data[3 * num_boxes + i];
            boxes.emplace_back(
                static_cast<int>(cx - w * 0.5f),
                static_cast<int>(cy - h * 0.5f),
                static_cast<int>(w),
                static_cast<int>(h));
            scores.push_back(conf);
        }

        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, scores, cfg_.yolo_conf_threshold, cfg_.yolo_nms_threshold, indices);

        std::vector<PersonDetection> results;
        results.reserve(indices.size());
        for (int idx : indices) {
            const auto& b = boxes[idx];
            PersonDetection det;
            det.u_norm = std::clamp((b.x + b.width * 0.5f) / static_cast<float>(in_w), 0.0f, 1.0f);
            det.v_norm = std::clamp((b.y + b.height * 0.5f) / static_cast<float>(in_h), 0.0f, 1.0f);
            det.width_norm = std::clamp(static_cast<float>(b.width) / static_cast<float>(in_w), 0.0f, 1.0f);
            det.height_norm = std::clamp(static_cast<float>(b.height) / static_cast<float>(in_h), 0.0f, 1.0f);
            det.confidence = scores[idx];
            results.push_back(det);
        }
        return results;
    }

private:
    std::unique_ptr<Ort::Session> session_;
    PipelineConfig cfg_;
    std::string input_name_;
    std::string output_name_;
    std::vector<float> input_tensor_;
    cv::Mat resized_, rgb_, float_img_;
};

std::unique_ptr<IDetector> createYoloOnnxDetector() {
    return std::make_unique<YoloOnnxDetector>();
}

} // namespace robot_vision
