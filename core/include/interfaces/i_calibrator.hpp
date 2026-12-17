#pragma once

#include "types.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace robot_vision {

class ICalibrator {
public:
    virtual ~ICalibrator() = default;
    virtual void configure(const CameraIntrinsics& intrinsics, const PipelineConfig& cfg) = 0;
    virtual std::vector<ArucoDetection> update(
        const cv::Mat& gray_frame,
        const cv::Mat& disparity_map,
        int64_t timestamp_ms) = 0;
    virtual std::vector<ArucoDetection> detectOnly(
        const cv::Mat& gray_frame,
        int64_t timestamp_ms) = 0;
    virtual void calibrateFromDepth(
        const cv::Mat& disparity_map,
        const std::vector<ArucoDetection>& arucos,
        int64_t timestamp_ms) = 0;
    virtual void reset() = 0;
    virtual CalibrationState state() const = 0;
    virtual float scaleFactor() const = 0;
};

} // namespace robot_vision
