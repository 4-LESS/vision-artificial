#include "interfaces/i_detector.hpp"

#include <onnxruntime_cxx_api.h>
#if __has_include(<nnapi_provider_factory.h>)
#include <nnapi_provider_factory.h>
#endif
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <memory>

namespace robot_vision {

class YoloOnnxDetector final : public IDetector {
public:
    YoloOnnxDetector() : env_(ORT_LOGGING_LEVEL_WARNING, "YoloDetector") {}

    bool init(const std::string& model_path, const PipelineConfig& cfg) override {
        cfg_ = cfg;
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#if __has_include(<nnapi_provider_factory.h>)
        OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, 0x001);
#endif
        try {
            session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
        } catch (...) {
            return false;
        }
        return session_ != nullptr;
    }

    std::vector<PersonDetection> detect(const cv::Mat& bgr_frame) override {
        if (!session_ || bgr_frame.empty()) return {};

        const int in_w = cfg_.yolo_input_width;
        const int in_h = cfg_.yolo_input_height;
        cv::Mat resized, rgb, float_img;
        cv::resize(bgr_frame, resized, cv::Size(in_w, in_h));
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

        std::vector<float> input_tensor(3 * in_h * in_w);
        std::vector<cv::Mat> chw(3);
        for (int c = 0; c < 3; ++c) {
            chw[c] = cv::Mat(in_h, in_w, CV_32FC1, input_tensor.data() + c * in_h * in_w);
        }
        cv::split(float_img, chw);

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
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    PipelineConfig cfg_;
};

std::unique_ptr<IDetector> createYoloOnnxDetector() {
    return std::make_unique<YoloOnnxDetector>();
}

} // namespace robot_vision
