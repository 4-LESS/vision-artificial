#pragma once

#include "interfaces/i_calibrator.hpp"
#include "interfaces/i_depth_estimator.hpp"
#include "interfaces/i_detector.hpp"
#include "types.hpp"
#include <memory>
#include <opencv2/core.hpp>

namespace robot_vision {

class VisionPipeline {
public:
    VisionPipeline(
        std::unique_ptr<IDetector> detector,
        std::unique_ptr<IDepthEstimator> depth_estimator,
        std::unique_ptr<ICalibrator> calibrator,
        const CameraIntrinsics& intrinsics,
        const PipelineConfig& config);

    FrameTelemetry processFrame(
        const cv::Mat& bgr_frame,
        int64_t timestamp_ms,
        cv::Mat* out_depth_vis = nullptr,
        float tap_u_norm = -1.0f,
        float tap_v_norm = -1.0f);

private:
    float sampleTorsoMedianDisparity(const cv::Mat& disparity_map, const PersonDetection& det) const;

    std::unique_ptr<IDetector> detector_;
    std::unique_ptr<IDepthEstimator> depth_estimator_;
    std::unique_ptr<ICalibrator> calibrator_;
    CameraIntrinsics intrinsics_;
    PipelineConfig config_;
};

std::unique_ptr<IDetector> createYoloOnnxDetector();
std::unique_ptr<IDepthEstimator> createDepthAnythingOnnx();
std::unique_ptr<ICalibrator> createArucoCalibrator();

} // namespace robot_vision
