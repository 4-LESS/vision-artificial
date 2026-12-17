#include <jni.h>
#include <android/log.h>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config_loader.hpp"
#include "vision_pipeline.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "RobotVisionJNI", __VA_ARGS__)

namespace {
std::unique_ptr<robot_vision::VisionPipeline> g_pipeline;
cv::Mat g_last_depth_rgba;
std::string g_active_model_id = "default";
}

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_robotvision_vision_NativeVisionEngine_nativeInit(
    JNIEnv* env, jobject,
    jstring yoloPath, jstring depthPath, jstring intrinsicsPath, jstring configPath) {
    const char* y_p = env->GetStringUTFChars(yoloPath, nullptr);
    const char* d_p = env->GetStringUTFChars(depthPath, nullptr);
    const char* i_p = env->GetStringUTFChars(intrinsicsPath, nullptr);
    const char* c_p = env->GetStringUTFChars(configPath, nullptr);

    robot_vision::CameraIntrinsics intrinsics;
    robot_vision::PipelineConfig cfg;
    robot_vision::ConfigLoader::loadCameraIntrinsics(i_p, intrinsics);
    robot_vision::ConfigLoader::loadPipelineConfig(c_p, cfg);

    auto detector = robot_vision::createYoloOnnxDetector();
    auto depth = robot_vision::createDepthAnythingOnnx();
    auto calibrator = robot_vision::createArucoCalibrator();

    bool det_ok = detector->init(y_p, cfg);
    bool dep_ok = depth->init(d_p, cfg);
    bool ok = det_ok && dep_ok;
    if (ok) {
        g_pipeline = std::make_unique<robot_vision::VisionPipeline>(
            std::move(detector), std::move(depth), std::move(calibrator), intrinsics, cfg);
        LOGI("VisionPipeline initialized successfully");
    } else {
        __android_log_print(ANDROID_LOG_ERROR, "RobotVisionJNI", "Init failed: det=%d dep=%d", det_ok, dep_ok);
    }

    env->ReleaseStringUTFChars(yoloPath, y_p);
    env->ReleaseStringUTFChars(depthPath, d_p);
    env->ReleaseStringUTFChars(intrinsicsPath, i_p);
    env->ReleaseStringUTFChars(configPath, c_p);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jfloatArray JNICALL
Java_com_robotvision_vision_NativeVisionEngine_nativeProcessFrame(
    JNIEnv* env, jobject,
    jobject yBuffer, jobject uBuffer, jobject vBuffer,
    jint width, jint height, jint yRowStride, jint uvRowStride, jint uvPixelStride,
    jlong timestampMs, jboolean wantDepthVis, jfloat tapUNorm, jfloat tapVNorm) {
    if (!g_pipeline) return nullptr;

    auto* y_ptr = static_cast<uint8_t*>(env->GetDirectBufferAddress(yBuffer));
    auto* u_ptr = static_cast<uint8_t*>(env->GetDirectBufferAddress(uBuffer));
    auto* v_ptr = static_cast<uint8_t*>(env->GetDirectBufferAddress(vBuffer));
    if (!y_ptr || !u_ptr || !v_ptr) return nullptr;

    cv::Mat y_plane(height, width, CV_8UC1, y_ptr, yRowStride);
    cv::Mat bgr;
    if (uvPixelStride == 2 && v_ptr + 1 == u_ptr) {
        cv::Mat uv_plane(height / 2, width / 2, CV_8UC2, v_ptr, uvRowStride);
        cv::cvtColorTwoPlane(y_plane, uv_plane, bgr, cv::COLOR_YUV2BGR_NV21);
    } else if (uvPixelStride == 2 && u_ptr + 1 == v_ptr) {
        cv::Mat uv_plane(height / 2, width / 2, CV_8UC2, u_ptr, uvRowStride);
        cv::cvtColorTwoPlane(y_plane, uv_plane, bgr, cv::COLOR_YUV2BGR_NV12);
    } else {
        std::vector<uint8_t> nv21(static_cast<size_t>(width) * height * 3 / 2);
        for (int r = 0; r < height; ++r) {
            std::memcpy(nv21.data() + r * width, y_ptr + r * yRowStride, width);
        }
        uint8_t* uv_dst = nv21.data() + width * height;
        for (int r = 0; r < height / 2; ++r) {
            for (int c = 0; c < width / 2; ++c) {
                *uv_dst++ = v_ptr[r * uvRowStride + c * uvPixelStride];
                *uv_dst++ = u_ptr[r * uvRowStride + c * uvPixelStride];
            }
        }
        cv::Mat yuv(height + height / 2, width, CV_8UC1, nv21.data());
        cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_NV21);
    }

    cv::Mat depth_vis;
    auto telemetry = g_pipeline->processFrame(
        bgr, y_plane, static_cast<int64_t>(timestampMs),
        wantDepthVis ? &depth_vis : nullptr,
        tapUNorm, tapVNorm);

    if (wantDepthVis && !depth_vis.empty()) {
        cv::Mat small_bgr;
        cv::resize(depth_vis, small_bgr, cv::Size(256, 256));
        cv::cvtColor(small_bgr, g_last_depth_rgba, cv::COLOR_BGR2RGBA);
        static int dbg_cnt = 0;
        if (dbg_cnt++ % 30 == 0) {
            LOGI("Frame %dx%d | depth_vis %dx%d type=%d | rgba %dx%d cont=%d | infer=%.1fms",
                 width, height, depth_vis.cols, depth_vis.rows, depth_vis.type(),
                 g_last_depth_rgba.cols, g_last_depth_rgba.rows,
                 g_last_depth_rgba.isContinuous() ? 1 : 0, telemetry.inference_ms);
        }
    }

    // Pack: [state, scale, infer_ms, num_p, num_a, tap_z, depth_ms, depth_age_ms, using_remote, fb_active, local_fps, ai_fps, rtt_ms, srv_ms, ...]
    std::vector<float> packed;
    packed.push_back(static_cast<float>(telemetry.calibration_state));
    packed.push_back(telemetry.scale_factor);
    packed.push_back(telemetry.inference_ms);
    packed.push_back(static_cast<float>(telemetry.persons.size()));
    packed.push_back(static_cast<float>(telemetry.arucos.size()));
    packed.push_back(telemetry.tap_z_meters);
    packed.push_back(telemetry.depth_inference_ms);
    packed.push_back(telemetry.depth_age_ms);
    packed.push_back(telemetry.using_remote_depth ? 1.0f : 0.0f);
    packed.push_back(telemetry.remote_fallback_active ? 1.0f : 0.0f);
    packed.push_back(telemetry.local_loop_fps);
    packed.push_back(telemetry.ai_effective_fps);
    packed.push_back(telemetry.rtt_ms);
    packed.push_back(telemetry.server_infer_ms);

    for (const auto& p : telemetry.persons) {
        packed.push_back(p.u_norm);
        packed.push_back(p.v_norm);
        packed.push_back(p.width_norm);
        packed.push_back(p.height_norm);
        packed.push_back(p.z_meters);
        packed.push_back(p.confidence);
    }
    for (const auto& a : telemetry.arucos) {
        packed.push_back(static_cast<float>(a.id));
        for (float c : a.corners_norm) packed.push_back(c);
        packed.push_back(a.z_real_meters);
    }

    jfloatArray out = env->NewFloatArray(static_cast<jsize>(packed.size()));
    env->SetFloatArrayRegion(out, 0, static_cast<jsize>(packed.size()), packed.data());
    return out;
}

JNIEXPORT jboolean JNICALL
Java_com_robotvision_vision_NativeVisionEngine_nativeCopyDepthRgba(
    JNIEnv* env, jobject, jbyteArray outRgba) {
    if (g_last_depth_rgba.empty() || !g_last_depth_rgba.isContinuous()) return JNI_FALSE;
    const jsize len = static_cast<jsize>(g_last_depth_rgba.total() * g_last_depth_rgba.elemSize());
    if (env->GetArrayLength(outRgba) < len) return JNI_FALSE;
    env->SetByteArrayRegion(outRgba, 0, len, reinterpret_cast<const jbyte*>(g_last_depth_rgba.data));
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_robotvision_vision_NativeVisionEngine_nativeReloadDepthModel(
    JNIEnv* env, jobject,
    jstring id, jstring modelPath, jint inputWidth, jint inputHeight,
    jstring normType, jint numThreads, jint fallbackThreads, jstring ep,
    jstring remoteHost, jint remotePort, jint remoteTimeoutMs,
    jboolean remoteDetection, jstring fallbackLocalPath) {
    if (!g_pipeline) return JNI_FALSE;
    const char* id_c = env->GetStringUTFChars(id, nullptr);
    const char* path_c = env->GetStringUTFChars(modelPath, nullptr);
    const char* norm_c = env->GetStringUTFChars(normType, nullptr);
    const char* ep_c = env->GetStringUTFChars(ep, nullptr);
    const char* host_c = env->GetStringUTFChars(remoteHost, nullptr);
    const char* fb_c = env->GetStringUTFChars(fallbackLocalPath, nullptr);

    robot_vision::DepthModelConfig cfg;
    cfg.id = id_c;
    cfg.model_path = path_c;
    cfg.input_width = inputWidth;
    cfg.input_height = inputHeight;
    cfg.norm_type = norm_c;
    cfg.num_threads = numThreads;
    cfg.ort_fallback_threads = fallbackThreads;
    cfg.execution_provider = ep_c;
    cfg.remote_host = host_c;
    cfg.remote_port = remotePort;
    cfg.remote_timeout_ms = remoteTimeoutMs;
    cfg.remote_detection = (remoteDetection == JNI_TRUE);
    cfg.fallback_local_model_path = fb_c;

    const bool ok = g_pipeline->reloadDepthModel(cfg);
    if (ok) {
        g_active_model_id = cfg.id;
        LOGI("Hot-swapped depth model to: %s (%dx%d, ep=%s)", cfg.id.c_str(), inputWidth, inputHeight, ep_c);
    }

    env->ReleaseStringUTFChars(id, id_c);
    env->ReleaseStringUTFChars(modelPath, path_c);
    env->ReleaseStringUTFChars(normType, norm_c);
    env->ReleaseStringUTFChars(ep, ep_c);
    env->ReleaseStringUTFChars(remoteHost, host_c);
    env->ReleaseStringUTFChars(fallbackLocalPath, fb_c);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_robotvision_vision_NativeVisionEngine_nativeGetActiveDepthModelId(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_active_model_id.c_str());
}

} // extern "C"
