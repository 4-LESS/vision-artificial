#pragma once

#include "interfaces/i_depth_estimator.hpp"
#include "types.hpp"
#include <chrono>
#include <cstdint>
#include <memory>

namespace robot_vision {

class RemoteDepthEstimator final : public IDepthEstimator {
public:
    RemoteDepthEstimator() = default;
    ~RemoteDepthEstimator() override;

    bool init(const std::string& model_path, const PipelineConfig& cfg) override;
    bool init(const DepthModelConfig& cfg) override;
    cv::Mat estimate(const cv::Mat& bgr_frame) override;
    cv::Mat estimateWithDetections(
        const cv::Mat& bgr_frame,
        std::vector<PersonDetection>& out_dets,
        bool& out_has_dets,
        float& out_server_ms) override;
    bool isFallbackActive() const override { return fallback_active_; }

private:
    bool ensureConnected();
    void closeSocket();
    bool sendAll(const uint8_t* data, size_t len);
    bool recvAll(uint8_t* data, size_t len);

    DepthModelConfig cfg_;
    int sock_fd_ = -1;
    uint64_t frame_id_ = 0;
    bool fallback_active_ = false;
    std::chrono::steady_clock::time_point last_attempt_{};
    std::unique_ptr<IDepthEstimator> local_fallback_;
    cv::Mat resized_;
};

std::unique_ptr<IDepthEstimator> createRemoteDepthEstimator();

} // namespace robot_vision
