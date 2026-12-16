#pragma once

#include "types.hpp"
#include <string>

namespace robot_vision {

class ConfigLoader {
public:
    static bool loadCameraIntrinsics(const std::string& json_path, CameraIntrinsics& out);
    static bool loadPipelineConfig(const std::string& json_path, PipelineConfig& out);
};

} // namespace robot_vision
