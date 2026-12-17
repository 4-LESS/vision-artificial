#pragma once

#include "types.hpp"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace robot_vision {

class IDepthEstimator {
public:
    virtual ~IDepthEstimator() = default;
    virtual bool init(const std::string& model_path, const PipelineConfig& cfg) = 0;
    virtual bool init(const DepthModelConfig& cfg) = 0;
    virtual cv::Mat estimate(const cv::Mat& bgr_frame) = 0;
    virtual cv::Mat estimateWithDetections(
        const cv::Mat& bgr_frame,
        std::vector<PersonDetection>& out_dets,
        bool& out_has_dets,
        float& out_server_ms) {
        out_dets.clear();
        out_has_dets = false;
        out_server_ms = 0.0f;
        return estimate(bgr_frame);
    }
    virtual bool isFallbackActive() const { return false; }
};

} // namespace robot_vision
