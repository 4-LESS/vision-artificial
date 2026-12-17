#pragma once

#include "interfaces/i_depth_estimator.hpp"
#include "types.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <thread>

namespace robot_vision {

struct DepthResult {
    uint64_t frame_id = 0;
    int64_t timestamp_ms = 0;
    float inference_ms = 0.0f;
    float server_infer_ms = 0.0f;
    float rtt_ms = 0.0f;
    bool fallback_active = false;
    bool has_remote_detections = false;
    std::vector<PersonDetection> remote_detections;
    cv::Mat depth_map;
};

class AsyncDepthWorker {
public:
    explicit AsyncDepthWorker(std::unique_ptr<IDepthEstimator> estimator);
    ~AsyncDepthWorker();

    AsyncDepthWorker(const AsyncDepthWorker&) = delete;
    AsyncDepthWorker& operator=(const AsyncDepthWorker&) = delete;

    void submitFrame(uint64_t frame_id, int64_t timestamp_ms, const cv::Mat& bgr_frame);
    DepthResult getLatestDepth();
    bool reloadModel(const DepthModelConfig& cfg);
    void stop();

private:
    void workerLoop();

    std::unique_ptr<IDepthEstimator> estimator_;
    std::mutex input_mutex_;
    std::condition_variable cv_;
    cv::Mat pending_bgr_;
    uint64_t pending_frame_id_ = 0;
    int64_t pending_timestamp_ms_ = 0;
    bool has_pending_ = false;
    bool stop_requested_ = false;
    bool pause_requested_ = false;
    bool worker_busy_ = false;
    std::condition_variable state_cv_;

    std::mutex result_mutex_;
    DepthResult latest_result_;
    std::thread worker_thread_;
};

} // namespace robot_vision
