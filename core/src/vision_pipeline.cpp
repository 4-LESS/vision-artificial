#include "vision_pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <vector>

namespace robot_vision {

VisionPipeline::VisionPipeline(
    std::unique_ptr<IDetector> detector,
    std::unique_ptr<IDepthEstimator> depth_estimator,
    std::unique_ptr<ICalibrator> calibrator,
    const CameraIntrinsics& intrinsics,
    const PipelineConfig& config)
    : detector_(std::move(detector)),
      depth_estimator_(std::move(depth_estimator)),
      calibrator_(std::move(calibrator)),
      intrinsics_(intrinsics),
      config_(config) {
    if (calibrator_) {
        calibrator_->configure(intrinsics_, config_);
    }
}

FrameTelemetry VisionPipeline::processFrame(
    const cv::Mat& bgr_frame,
    const cv::Mat& gray_frame,
    int64_t timestamp_ms,
    cv::Mat* out_depth_vis,
    float tap_u_norm,
    float tap_v_norm) {
    const auto t0 = std::chrono::steady_clock::now();

    FrameTelemetry telemetry;
    telemetry.timestamp_ms = timestamp_ms;
    std::unique_lock<std::mutex> lock(swap_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || bgr_frame.empty()) return telemetry;

    auto persons = detector_ ? detector_->detect(bgr_frame) : std::vector<PersonDetection>{};
    const auto td0 = std::chrono::steady_clock::now();
    cv::Mat disparity = depth_estimator_ ? depth_estimator_->estimate(bgr_frame) : cv::Mat{};
    const auto td1 = std::chrono::steady_clock::now();
    const cv::Mat& aruco_input = gray_frame.empty() ? bgr_frame : gray_frame;
    auto arucos = calibrator_ ? calibrator_->update(aruco_input, disparity, timestamp_ms) : std::vector<ArucoDetection>{};

    const float scale = calibrator_ ? calibrator_->scaleFactor() : 0.0f;
    for (auto& p : persons) {
        if (scale > 0.0f && !disparity.empty()) {
            const float d_torso = sampleTorsoMedianDisparity(disparity, p);
            if (d_torso > 1e-4f) {
                p.z_meters = 1.0f / (scale * d_torso);
            }
        }
    }

    if (out_depth_vis != nullptr && !disparity.empty()) {
        cv::Mat norm;
        cv::normalize(disparity, norm, 0, 255, cv::NORM_MINMAX, CV_8UC1);
        cv::applyColorMap(norm, *out_depth_vis, cv::COLORMAP_INFERNO);
    }

    if (tap_u_norm >= 0.0f && tap_v_norm >= 0.0f && scale > 0.0f && !disparity.empty()) {
        const int tx = std::clamp(static_cast<int>(tap_u_norm * disparity.cols), 0, disparity.cols - 1);
        const int ty = std::clamp(static_cast<int>(tap_v_norm * disparity.rows), 0, disparity.rows - 1);
        const float d_tap = disparity.at<float>(ty, tx);
        if (d_tap > 1e-4f) {
            telemetry.tap_z_meters = 1.0f / (scale * d_tap);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    telemetry.calibration_state = calibrator_ ? calibrator_->state() : CalibrationState::NEEDS_RECALIBRATION;
    telemetry.scale_factor = scale;
    telemetry.inference_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    telemetry.depth_inference_ms = std::chrono::duration<float, std::milli>(td1 - td0).count();
    telemetry.active_depth_model_id = active_depth_model_id_;
    telemetry.persons = std::move(persons);
    telemetry.arucos = std::move(arucos);
    return telemetry;
}

bool VisionPipeline::reloadDepthModel(const DepthModelConfig& cfg) {
    std::lock_guard<std::mutex> lock(swap_mutex_);
    depth_estimator_.reset();
    try {
        auto next_depth = createDepthAnythingOnnx();
        if (!next_depth || !next_depth->init(cfg)) {
            return false;
        }
        depth_estimator_ = std::move(next_depth);
        active_depth_model_id_ = cfg.id;
        if (calibrator_) {
            calibrator_->reset();
        }
        return true;
    } catch (...) {
        return false;
    }
}

float VisionPipeline::sampleTorsoMedianDisparity(const cv::Mat& disparity_map, const PersonDetection& det) const {
    const int w = disparity_map.cols;
    const int h = disparity_map.rows;
    const float crop = config_.torso_crop_ratio;

    const int cx = static_cast<int>(det.u_norm * w);
    const int cy = static_cast<int>(det.v_norm * h);
    const int rw = std::max(1, static_cast<int>(det.width_norm * w * crop));
    const int rh = std::max(1, static_cast<int>(det.height_norm * h * crop));

    cv::Rect roi(cx - rw / 2, cy - rh / 2, rw, rh);
    roi &= cv::Rect(0, 0, w, h);
    if (roi.empty()) return 0.0f;

    std::vector<float> vals;
    vals.reserve(roi.area());
    for (int y = roi.y; y < roi.y + roi.height; ++y) {
        const float* row = disparity_map.ptr<float>(y);
        for (int x = roi.x; x < roi.x + roi.width; ++x) {
            if (row[x] > 1e-4f) vals.push_back(row[x]);
        }
    }
    if (vals.empty()) return 0.0f;
    std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
    return vals[vals.size() / 2];
}

} // namespace robot_vision
