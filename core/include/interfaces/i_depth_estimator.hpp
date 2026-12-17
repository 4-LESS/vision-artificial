#pragma once

#include "types.hpp"
#include <opencv2/core.hpp>
#include <string>

namespace robot_vision {

class IDepthEstimator {
public:
    virtual ~IDepthEstimator() = default;
    virtual bool init(const std::string& model_path, const PipelineConfig& cfg) = 0;
    virtual bool init(const DepthModelConfig& cfg) = 0;
    virtual cv::Mat estimate(const cv::Mat& bgr_frame) = 0;
    virtual bool isFallbackActive() const { return false; }
};

} // namespace robot_vision
