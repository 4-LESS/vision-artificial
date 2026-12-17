#include "async_depth_worker.hpp"
#include "remote_depth_estimator.hpp"
#include "vision_pipeline.hpp"

#include <chrono>
#include <exception>
#include <iostream>

namespace robot_vision {

AsyncDepthWorker::AsyncDepthWorker(std::unique_ptr<IDepthEstimator> estimator)
    : estimator_(std::move(estimator)) {
    worker_thread_ = std::thread(&AsyncDepthWorker::workerLoop, this);
}

AsyncDepthWorker::~AsyncDepthWorker() {
    stop();
}

void AsyncDepthWorker::stop() {
    {
        std::lock_guard<std::mutex> lock(input_mutex_);
        if (stop_requested_) return;
        stop_requested_ = true;
    }
    cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void AsyncDepthWorker::submitFrame(uint64_t frame_id, int64_t timestamp_ms, const cv::Mat& bgr_frame) {
    if (bgr_frame.empty()) return;
    std::unique_lock<std::mutex> lock(input_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || stop_requested_ || pause_requested_) return;

    bgr_frame.copyTo(pending_bgr_);
    pending_frame_id_ = frame_id;
    pending_timestamp_ms_ = timestamp_ms;
    has_pending_ = true;
    cv_.notify_one();
}

DepthResult AsyncDepthWorker::getLatestDepth() {
    std::lock_guard<std::mutex> lock(result_mutex_);
    return latest_result_;
}

bool AsyncDepthWorker::reloadModel(const DepthModelConfig& cfg) {
    std::unique_lock<std::mutex> lock(input_mutex_);
    pause_requested_ = true;
    has_pending_ = false;
    state_cv_.wait(lock, [this] { return !worker_busy_ || stop_requested_; });

    estimator_.reset();
    bool ok = false;
    try {
        auto next = (cfg.execution_provider == "remote")
            ? createRemoteDepthEstimator()
            : createDepthAnythingOnnx();
        if (next && next->init(cfg)) {
            estimator_ = std::move(next);
            ok = true;
        }
    } catch (...) {
        ok = false;
    }

    {
        std::lock_guard<std::mutex> rlock(result_mutex_);
        latest_result_ = DepthResult{};
    }

    pause_requested_ = false;
    state_cv_.notify_all();
    cv_.notify_all();
    return ok;
}

void AsyncDepthWorker::workerLoop() {
    while (true) {
        cv::Mat frame;
        uint64_t fid = 0;
        int64_t ts = 0;
        {
            std::unique_lock<std::mutex> lock(input_mutex_);
            cv_.wait(lock, [this] {
                return stop_requested_ || (!pause_requested_ && has_pending_);
            });
            if (stop_requested_) break;

            frame = pending_bgr_.clone();
            fid = pending_frame_id_;
            ts = pending_timestamp_ms_;
            has_pending_ = false;
            worker_busy_ = true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<PersonDetection> dets;
        bool has_dets = false;
        float srv_ms = 0.0f;
        cv::Mat depth;
        bool fb = false;
        try {
            if (estimator_) {
                depth = estimator_->estimateWithDetections(frame, dets, has_dets, srv_ms);
                fb = estimator_->isFallbackActive();
            }
        } catch (const std::exception& e) {
            std::cerr << "[AsyncDepthWorker] Inference error: " << e.what() << std::endl;
            depth.release();
        } catch (...) {
            std::cerr << "[AsyncDepthWorker] Unknown inference error" << std::endl;
            depth.release();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

        if (!depth.empty()) {
            std::lock_guard<std::mutex> rlock(result_mutex_);
            latest_result_.frame_id = fid;
            latest_result_.timestamp_ms = ts;
            latest_result_.inference_ms = ms;
            latest_result_.rtt_ms = ms;
            latest_result_.server_infer_ms = srv_ms;
            latest_result_.fallback_active = fb;
            latest_result_.has_remote_detections = has_dets;
            latest_result_.remote_detections = std::move(dets);
            latest_result_.depth_map = std::move(depth);
        }

        {
            std::lock_guard<std::mutex> lock(input_mutex_);
            worker_busy_ = false;
        }
        state_cv_.notify_all();
    }
}

} // namespace robot_vision
