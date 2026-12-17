#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace robot_vision {

enum class CalibrationState : int32_t {
    CALIBRATED = 0,
    DEGRADED = 1,
    NEEDS_RECALIBRATION = 2
};

struct PersonDetection {
    float u_norm = 0.0f;
    float v_norm = 0.0f;
    float width_norm = 0.0f;
    float height_norm = 0.0f;
    float z_meters = -1.0f;
    float confidence = 0.0f;
};

struct ArucoDetection {
    int32_t id = -1;
    std::array<float, 8> corners_norm{}; // x0,y0, x1,y1, x2,y2, x3,y3
    float z_real_meters = 0.0f;
};

struct DepthModelConfig {
    std::string id = "default";
    std::string model_path;
    int input_width = 256;
    int input_height = 256;
    std::string norm_type = "imagenet"; // "imagenet" | "zero_one"
    int num_threads = 4;
    int ort_fallback_threads = 1;
    std::string execution_provider = "xnnpack"; // "xnnpack" | "cpu" | "nnapi" | "remote"
    std::string remote_host = "127.0.0.1";
    int remote_port = 5005;
    int remote_timeout_ms = 200;
    int jpeg_quality = 85;
    bool remote_detection = false;
    std::string fallback_local_model_id;
    std::string fallback_local_model_path;
};

struct FrameTelemetry {
    int64_t timestamp_ms = 0;
    CalibrationState calibration_state = CalibrationState::NEEDS_RECALIBRATION;
    float scale_factor = 0.0f;
    float inference_ms = 0.0f;
    float depth_inference_ms = 0.0f;
    float depth_age_ms = 0.0f;
    float local_loop_fps = 0.0f;
    float ai_effective_fps = 0.0f;
    float rtt_ms = 0.0f;
    float server_infer_ms = 0.0f;
    std::string active_depth_model_id = "default";
    bool using_remote_depth = false;
    bool remote_fallback_active = false;
    float tap_z_meters = -1.0f;
    std::vector<PersonDetection> persons;
    std::vector<ArucoDetection> arucos;
};

struct CameraIntrinsics {
    std::string device_profile = "samsung_galaxy_s25_fe";
    int image_width = 640;
    int image_height = 480;
    double fx = 520.0;
    double fy = 520.0;
    double cx = 320.0;
    double cy = 240.0;
    std::array<double, 5> dist_coeffs{0.0, 0.0, 0.0, 0.0, 0.0};
};

struct PipelineConfig {
    int yolo_input_width = 320;
    int yolo_input_height = 320;
    float yolo_conf_threshold = 0.45f;
    float yolo_nms_threshold = 0.45f;
    int yolo_person_class_id = 0;
    std::string yolo_execution_provider = "cpu";
    int yolo_num_threads = 4;
    int depth_input_width = 256;
    int depth_input_height = 256;
    std::string aruco_dictionary = "DICT_4X4_50";
    float aruco_marker_size_m = 0.10f;
    float ema_alpha = 0.25f;
    float torso_crop_ratio = 0.40f;
    int64_t degraded_timeout_ms = 5000;
    int64_t recalibration_timeout_ms = 15000;
    double luminance_jump_threshold = 35.0;
    double variance_jump_threshold = 25.0;
};

} // namespace robot_vision
