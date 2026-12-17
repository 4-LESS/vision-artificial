#pragma once

#include "async_depth_worker.hpp"
#include "interfaces/i_calibrator.hpp"
#include "interfaces/i_depth_estimator.hpp"
#include "interfaces/i_detector.hpp"
#include "types.hpp"
#include <deque>
#include <memory>
#include <mutex>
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
        const cv::Mat& gray_frame,
        int64_t timestamp_ms,
        cv::Mat* out_depth_vis = nullptr,
        float tap_u_norm = -1.0f,
        float tap_v_norm = -1.0f);

    bool reloadDepthModel(const DepthModelConfig& cfg);

private:
    float sampleTorsoMedianDisparity(const cv::Mat& disparity_map, const PersonDetection& det) const;

    std::unique_ptr<IDetector> detector_;
    std::unique_ptr<AsyncDepthWorker> depth_worker_;
    std::unique_ptr<ICalibrator> calibrator_;
    CameraIntrinsics intrinsics_;
    PipelineConfig config_;
    std::mutex swap_mutex_;
    std::string active_depth_model_id_ = "default";
    bool using_remote_depth_ = false;
    bool remote_detection_ = false;
    uint64_t frame_counter_ = 0;
    uint64_t last_calibrated_depth_frame_id_ = 0;
    uint64_t last_ai_frame_id_ = 0;
    std::deque<int64_t> local_ts_window_;
    std::deque<int64_t> ai_ts_window_;
    struct ArucoHistoryEntry {
        uint64_t frame_id = 0;
        std::vector<ArucoDetection> detections;
    };
    std::deque<ArucoHistoryEntry> aruco_history_;
};

std::unique_ptr<IDetector> createYoloOnnxDetector();
std::unique_ptr<IDepthEstimator> createDepthAnythingOnnx();
std::unique_ptr<ICalibrator> createArucoCalibrator();

} // namespace robot_vision
