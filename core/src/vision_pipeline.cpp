#include "vision_pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace robot_vision {

VisionPipeline::VisionPipeline(
    std::unique_ptr<IDetector> detector,
    std::unique_ptr<IDepthEstimator> depth_estimator,
    std::unique_ptr<ICalibrator> calibrator,
    const CameraIntrinsics& intrinsics,
    const PipelineConfig& config)
    : detector_(std::move(detector)),
      depth_worker_(std::make_unique<AsyncDepthWorker>(std::move(depth_estimator))),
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

    const uint64_t fid = ++frame_counter_;
    if (depth_worker_) {
        depth_worker_->submitFrame(fid, timestamp_ms, bgr_frame);
    }

    auto persons = detector_ ? detector_->detect(bgr_frame) : std::vector<PersonDetection>{};
    const cv::Mat& aruco_input = gray_frame.empty() ? bgr_frame : gray_frame;
    auto arucos = calibrator_ ? calibrator_->detectOnly(aruco_input, timestamp_ms) : std::vector<ArucoDetection>{};

    if (!arucos.empty()) {
        aruco_history_.push_back({fid, arucos});
        if (aruco_history_.size() > 8) aruco_history_.pop_front();
    }

    DepthResult depth_res = depth_worker_ ? depth_worker_->getLatestDepth() : DepthResult{};
    const cv::Mat& disparity = depth_res.depth_map;

    if (calibrator_ && !disparity.empty() && depth_res.frame_id > last_calibrated_depth_frame_id_) {
        for (auto it = aruco_history_.rbegin(); it != aruco_history_.rend(); ++it) {
            const int64_t diff = static_cast<int64_t>(depth_res.frame_id) - static_cast<int64_t>(it->frame_id);
            if (std::abs(diff) <= 1) {
                calibrator_->calibrateFromDepth(disparity, it->detections, timestamp_ms);
                last_calibrated_depth_frame_id_ = depth_res.frame_id;
                break;
            }
        }
    }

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
    telemetry.depth_inference_ms = depth_res.inference_ms;
    telemetry.depth_age_ms = (depth_res.timestamp_ms > 0) ? static_cast<float>(timestamp_ms - depth_res.timestamp_ms) : 0.0f;
    telemetry.active_depth_model_id = active_depth_model_id_;
    telemetry.using_remote_depth = using_remote_depth_;
    telemetry.remote_fallback_active = using_remote_depth_ && depth_res.fallback_active;
    telemetry.persons = std::move(persons);
    telemetry.arucos = std::move(arucos);
    return telemetry;
}

bool VisionPipeline::reloadDepthModel(const DepthModelConfig& cfg) {
    std::lock_guard<std::mutex> lock(swap_mutex_);
    if (!depth_worker_ || !depth_worker_->reloadModel(cfg)) {
        return false;
    }
    active_depth_model_id_ = cfg.id;
    using_remote_depth_ = (cfg.execution_provider == "remote");
    last_calibrated_depth_frame_id_ = 0;
    aruco_history_.clear();
    if (calibrator_) {
        calibrator_->reset();
    }
    return true;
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
