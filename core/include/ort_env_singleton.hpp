#pragma once

#include <onnxruntime_cxx_api.h>

namespace robot_vision {

inline Ort::Env& getSharedOrtEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "RobotVisionORT");
    return env;
}

} // namespace robot_vision
