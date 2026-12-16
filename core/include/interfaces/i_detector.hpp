#pragma once

#include "types.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace robot_vision {

class IDetector {
public:
    virtual ~IDetector() = default;
    virtual bool init(const std::string& model_path, const PipelineConfig& cfg) = 0;
    virtual std::vector<PersonDetection> detect(const cv::Mat& bgr_frame) = 0;
};

} // namespace robot_vision
