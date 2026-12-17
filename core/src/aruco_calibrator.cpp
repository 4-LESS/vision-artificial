#include "interfaces/i_calibrator.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <algorithm>
#include <cmath>
#include <memory>

namespace robot_vision {

class ArucoCalibrator final : public ICalibrator {
public:
    void configure(const CameraIntrinsics& intrinsics, const PipelineConfig& cfg) override {
        intrinsics_ = intrinsics;
        cfg_ = cfg;
        camera_matrix_ = cv::Mat::eye(3, 3, CV_64F);
        camera_matrix_.at<double>(0, 0) = intrinsics.fx;
        camera_matrix_.at<double>(1, 1) = intrinsics.fy;
        camera_matrix_.at<double>(0, 2) = intrinsics.cx;
        camera_matrix_.at<double>(1, 2) = intrinsics.cy;
        dist_coeffs_ = cv::Mat(1, 5, CV_64F, const_cast<double*>(intrinsics.dist_coeffs.data())).clone();
        auto dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50);
        detector_ = std::make_unique<cv::aruco::ArucoDetector>(dict, cv::aruco::DetectorParameters());
    }

    std::vector<ArucoDetection> update(
        const cv::Mat& gray_frame,
        const cv::Mat& disparity_map,
        int64_t timestamp_ms) override {
        auto detections = detectOnly(gray_frame, timestamp_ms);
        calibrateFromDepth(disparity_map, detections, timestamp_ms);
        return detections;
    }

    std::vector<ArucoDetection> detectOnly(
        const cv::Mat& gray_frame,
        int64_t timestamp_ms) override {
        if (!detector_ || gray_frame.empty()) return {};

        updateLuminanceState(gray_frame);

        std::vector<int> ids;
        std::vector<std::vector<cv::Point2f>> corners;
        detector_->detectMarkers(gray_frame, corners, ids);

        const float half = cfg_.aruco_marker_size_m * 0.5f;
        const std::vector<cv::Point3f> obj_pts{
            {-half,  half, 0.0f},
            { half,  half, 0.0f},
            { half, -half, 0.0f},
            {-half, -half, 0.0f}
        };

        std::vector<ArucoDetection> detections;
        for (size_t i = 0; i < ids.size(); ++i) {
            cv::Vec3d rvec, tvec;
            if (!cv::solvePnP(obj_pts, corners[i], camera_matrix_, dist_coeffs_, rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE)) {
                continue;
            }
            const float z_real = static_cast<float>(tvec[2]);
            if (z_real <= 0.05f) continue;

            ArucoDetection det;
            det.id = ids[i];
            det.z_real_meters = z_real;
            for (int k = 0; k < 4; ++k) {
                det.corners_norm[2 * k] = corners[i][k].x / static_cast<float>(gray_frame.cols);
                det.corners_norm[2 * k + 1] = corners[i][k].y / static_cast<float>(gray_frame.rows);
            }
            detections.push_back(det);
        }

        if (detections.empty() && last_calibrated_ms_ > 0) {
            const int64_t elapsed = timestamp_ms - last_calibrated_ms_;
            if (elapsed >= cfg_.recalibration_timeout_ms) {
                state_ = CalibrationState::NEEDS_RECALIBRATION;
            } else if (elapsed >= cfg_.degraded_timeout_ms && state_ == CalibrationState::CALIBRATED) {
                state_ = CalibrationState::DEGRADED;
            }
        }
        return detections;
    }

    void calibrateFromDepth(
        const cv::Mat& disparity_map,
        const std::vector<ArucoDetection>& arucos,
        int64_t timestamp_ms) override {
        if (disparity_map.empty() || arucos.empty()) return;
        for (const auto& det : arucos) {
            std::vector<cv::Point2f> disp_poly(4);
            for (int k = 0; k < 4; ++k) {
                disp_poly[k].x = det.corners_norm[2 * k] * static_cast<float>(disparity_map.cols);
                disp_poly[k].y = det.corners_norm[2 * k + 1] * static_cast<float>(disparity_map.rows);
            }
            const float d_med = samplePolygonMedian(disparity_map, disp_poly);
            if (d_med > 1e-4f) {
                const float s_inst = 1.0f / (det.z_real_meters * d_med);
                scale_factor_ = (scale_factor_ <= 0.0f)
                    ? s_inst
                    : (cfg_.ema_alpha * s_inst + (1.0f - cfg_.ema_alpha) * scale_factor_);
                last_calibrated_ms_ = timestamp_ms;
                state_ = CalibrationState::CALIBRATED;
            }
        }
    }

    void reset() override {
        state_ = CalibrationState::NEEDS_RECALIBRATION;
        scale_factor_ = 0.0f;
        last_calibrated_ms_ = 0;
        has_prev_luma_ = false;
        prev_luma_mean_ = 0.0;
        prev_luma_std_ = 0.0;
    }

    CalibrationState state() const override { return state_; }
    float scaleFactor() const override { return scale_factor_; }

private:
    void updateLuminanceState(const cv::Mat& gray) {
        cv::resize(gray, small_gray_, cv::Size(160, 120), 0, 0, cv::INTER_AREA);
        cv::Scalar mean, stddev;
        cv::meanStdDev(small_gray_, mean, stddev);
        if (has_prev_luma_) {
            if (std::abs(mean[0] - prev_luma_mean_) > cfg_.luminance_jump_threshold ||
                std::abs(stddev[0] - prev_luma_std_) > cfg_.variance_jump_threshold) {
                if (state_ == CalibrationState::CALIBRATED) {
                    state_ = CalibrationState::DEGRADED;
                }
            }
        }
        prev_luma_mean_ = mean[0];
        prev_luma_std_ = stddev[0];
        has_prev_luma_ = true;
    }

    float samplePolygonMedian(const cv::Mat& disp, const std::vector<cv::Point2f>& poly) const {
        if (disp.empty() || poly.size() < 4) return 0.0f;
        cv::Rect roi = cv::boundingRect(poly) & cv::Rect(0, 0, disp.cols, disp.rows);
        if (roi.empty()) return 0.0f;
        std::vector<float> vals;
        vals.reserve(roi.area());
        for (int y = roi.y; y < roi.y + roi.height; ++y) {
            const float* row = disp.ptr<float>(y);
            for (int x = roi.x; x < roi.x + roi.width; ++x) {
                if (row[x] > 1e-4f) vals.push_back(row[x]);
            }
        }
        if (vals.empty()) return 0.0f;
        std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
        return vals[vals.size() / 2];
    }

    CameraIntrinsics intrinsics_;
    PipelineConfig cfg_;
    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    std::unique_ptr<cv::aruco::ArucoDetector> detector_;
    CalibrationState state_ = CalibrationState::NEEDS_RECALIBRATION;
    float scale_factor_ = 0.0f;
    int64_t last_calibrated_ms_ = 0;
    bool has_prev_luma_ = false;
    double prev_luma_mean_ = 0.0;
    double prev_luma_std_ = 0.0;
    cv::Mat small_gray_;
};

std::unique_ptr<ICalibrator> createArucoCalibrator() {
    return std::make_unique<ArucoCalibrator>();
}

} // namespace robot_vision
