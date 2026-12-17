#include "config_loader.hpp"

#include <fstream>
#include <regex>
#include <sstream>

namespace robot_vision {
namespace {

std::string readFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool extractDouble(const std::string& json, const std::string& key, double& out) {
    std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");
    std::smatch m;
    if (std::regex_search(json, m, re)) {
        out = std::stod(m[1].str());
        return true;
    }
    return false;
}

bool extractInt(const std::string& json, const std::string& key, int& out) {
    double val = 0.0;
    if (extractDouble(json, key, val)) {
        out = static_cast<int>(val);
        return true;
    }
    return false;
}

bool extractString(const std::string& json, const std::string& key, std::string& out) {
    std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch m;
    if (std::regex_search(json, m, re)) {
        out = m[1].str();
        return true;
    }
    return false;
}

} // namespace

bool ConfigLoader::loadCameraIntrinsics(const std::string& json_path, CameraIntrinsics& out) {
    const std::string json = readFile(json_path);
    if (json.empty()) return false;
    extractString(json, "device_profile", out.device_profile);
    extractInt(json, "image_width", out.image_width);
    extractInt(json, "image_height", out.image_height);
    extractDouble(json, "fx", out.fx);
    extractDouble(json, "fy", out.fy);
    extractDouble(json, "cx", out.cx);
    extractDouble(json, "cy", out.cy);
    return true;
}

bool ConfigLoader::loadPipelineConfig(const std::string& json_path, PipelineConfig& out) {
    const std::string json = readFile(json_path);
    if (json.empty()) return false;
    extractInt(json, "yolo_input_width", out.yolo_input_width);
    extractInt(json, "yolo_input_height", out.yolo_input_height);
    double tmp = 0.0;
    if (extractDouble(json, "yolo_conf_threshold", tmp)) out.yolo_conf_threshold = static_cast<float>(tmp);
    if (extractDouble(json, "yolo_nms_threshold", tmp)) out.yolo_nms_threshold = static_cast<float>(tmp);
    extractInt(json, "yolo_person_class_id", out.yolo_person_class_id);
    extractString(json, "yolo_execution_provider", out.yolo_execution_provider);
    extractInt(json, "yolo_num_threads", out.yolo_num_threads);
    extractInt(json, "depth_input_width", out.depth_input_width);
    extractInt(json, "depth_input_height", out.depth_input_height);
    extractString(json, "aruco_dictionary", out.aruco_dictionary);
    if (extractDouble(json, "aruco_marker_size_m", tmp)) out.aruco_marker_size_m = static_cast<float>(tmp);
    if (extractDouble(json, "ema_alpha", tmp)) out.ema_alpha = static_cast<float>(tmp);
    if (extractDouble(json, "torso_crop_ratio", tmp)) out.torso_crop_ratio = static_cast<float>(tmp);
    int64_t t_deg = out.degraded_timeout_ms;
    int t_int = 0;
    if (extractInt(json, "degraded_timeout_ms", t_int)) out.degraded_timeout_ms = t_int;
    if (extractInt(json, "recalibration_timeout_ms", t_int)) out.recalibration_timeout_ms = t_int;
    (void)t_deg;
    extractDouble(json, "luminance_jump_threshold", out.luminance_jump_threshold);
    extractDouble(json, "variance_jump_threshold", out.variance_jump_threshold);
    return true;
}

} // namespace robot_vision
