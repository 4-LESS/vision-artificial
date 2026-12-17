#include "remote_depth_estimator.hpp"
#include "vision_pipeline.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cstring>
#include <vector>

namespace robot_vision {
namespace {
#pragma pack(push, 1)
struct RvdpRequestHeader {
    char magic[4];
    uint64_t frame_id;
    uint16_t req_w;
    uint16_t req_h;
    uint32_t payload_len;
};
struct RvdpResponseHeader {
    char magic[4];
    uint64_t frame_id;
    uint16_t out_w;
    uint16_t out_h;
    float min_val;
    float max_val;
    float server_infer_ms;
    uint16_t num_detections;
    uint16_t reserved;
    uint32_t depth_payload_len;
};
#pragma pack(pop)
} // namespace

RemoteDepthEstimator::~RemoteDepthEstimator() {
    closeSocket();
}

bool RemoteDepthEstimator::init(const std::string& model_path, const PipelineConfig& cfg) {
    DepthModelConfig dcfg;
    dcfg.model_path = model_path;
    dcfg.fallback_local_model_path = model_path;
    dcfg.input_width = cfg.depth_input_width;
    dcfg.input_height = cfg.depth_input_height;
    return init(dcfg);
}

bool RemoteDepthEstimator::init(const DepthModelConfig& cfg) {
    cfg_ = cfg;
    closeSocket();
    if (!cfg_.fallback_local_model_path.empty()) {
        DepthModelConfig fb;
        fb.id = cfg_.fallback_local_model_id.empty() ? "local_fallback" : cfg_.fallback_local_model_id;
        fb.model_path = cfg_.fallback_local_model_path;
        fb.norm_type = cfg_.norm_type;
        fb.num_threads = cfg_.num_threads;
        fb.ort_fallback_threads = cfg_.ort_fallback_threads;
        fb.execution_provider = "cpu";
        auto local = createDepthAnythingOnnx();
        if (local && local->init(fb)) {
            local_fallback_ = std::move(local);
        }
    }
    ensureConnected();
    return true;
}

bool RemoteDepthEstimator::ensureConnected() {
    if (sock_fd_ >= 0) return true;
    const auto now = std::chrono::steady_clock::now();
    if (last_attempt_.time_since_epoch().count() > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_attempt_).count() < 3000) {
        return false;
    }
    last_attempt_ = now;

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;

    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    struct timeval tv{};
    tv.tv_sec = cfg_.remote_timeout_ms / 1000;
    tv.tv_usec = (cfg_.remote_timeout_ms % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.remote_port));
    if (::inet_pton(AF_INET, cfg_.remote_host.c_str(), &addr.sin_addr) <= 0 ||
        ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        fallback_active_ = true;
        return false;
    }

    sock_fd_ = fd;
    fallback_active_ = false;
    return true;
}

void RemoteDepthEstimator::closeSocket() {
    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
}

bool RemoteDepthEstimator::sendAll(const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(sock_fd_, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RemoteDepthEstimator::recvAll(uint8_t* data, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(sock_fd_, data + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

cv::Mat RemoteDepthEstimator::estimate(const cv::Mat& bgr_frame) {
    std::vector<PersonDetection> dets;
    bool has_dets = false;
    float srv_ms = 0.0f;
    return estimateWithDetections(bgr_frame, dets, has_dets, srv_ms);
}

cv::Mat RemoteDepthEstimator::estimateWithDetections(
    const cv::Mat& bgr_frame,
    std::vector<PersonDetection>& out_dets,
    bool& out_has_dets,
    float& out_server_ms) {
    out_dets.clear();
    out_has_dets = false;
    out_server_ms = 0.0f;
    if (bgr_frame.empty()) return {};

    if (ensureConnected()) {
        cv::resize(bgr_frame, resized_, cv::Size(cfg_.input_width, cfg_.input_height));
        std::vector<uint8_t> jpg;
        if (cv::imencode(".jpg", resized_, jpg, {cv::IMWRITE_JPEG_QUALITY, cfg_.jpeg_quality})) {
            RvdpRequestHeader req{};
            std::memcpy(req.magic, "RVQ1", 4);
            req.frame_id = ++frame_id_;
            req.req_w = static_cast<uint16_t>(cfg_.input_width);
            req.req_h = static_cast<uint16_t>(cfg_.input_height);
            req.payload_len = static_cast<uint32_t>(jpg.size());

            RvdpResponseHeader resp{};
            if (sendAll(reinterpret_cast<const uint8_t*>(&req), sizeof(req)) &&
                sendAll(jpg.data(), jpg.size()) &&
                recvAll(reinterpret_cast<uint8_t*>(&resp), sizeof(resp)) &&
                std::memcmp(resp.magic, "RVR2", 4) == 0 &&
                resp.depth_payload_len == static_cast<uint32_t>(resp.out_w) * resp.out_h * sizeof(uint16_t)) {
                bool ok = true;
                if (resp.num_detections > 0) {
                    std::vector<float> det_buf(static_cast<size_t>(resp.num_detections) * 5);
                    ok = recvAll(reinterpret_cast<uint8_t*>(det_buf.data()), det_buf.size() * sizeof(float));
                    if (ok) {
                        out_dets.reserve(resp.num_detections);
                        for (uint16_t i = 0; i < resp.num_detections; ++i) {
                            const float x1 = det_buf[i * 5 + 0];
                            const float y1 = det_buf[i * 5 + 1];
                            const float x2 = det_buf[i * 5 + 2];
                            const float y2 = det_buf[i * 5 + 3];
                            PersonDetection p;
                            p.u_norm = (x1 + x2) * 0.5f;
                            p.v_norm = (y1 + y2) * 0.5f;
                            p.width_norm = std::max(0.0f, x2 - x1);
                            p.height_norm = std::max(0.0f, y2 - y1);
                            p.confidence = det_buf[i * 5 + 4];
                            out_dets.push_back(p);
                        }
                    }
                }
                std::vector<uint16_t> u16(static_cast<size_t>(resp.out_w) * resp.out_h);
                if (ok && recvAll(reinterpret_cast<uint8_t*>(u16.data()), resp.depth_payload_len)) {
                    cv::Mat out(resp.out_h, resp.out_w, CV_32FC1);
                    const float span = resp.max_val - resp.min_val;
                    for (int y = 0; y < resp.out_h; ++y) {
                        float* row = out.ptr<float>(y);
                        const uint16_t* src = u16.data() + static_cast<size_t>(y) * resp.out_w;
                        for (int x = 0; x < resp.out_w; ++x) {
                            row[x] = resp.min_val + (static_cast<float>(src[x]) / 65535.0f) * span;
                        }
                    }
                    fallback_active_ = false;
                    out_has_dets = cfg_.remote_detection;
                    out_server_ms = resp.server_infer_ms;
                    return out;
                }
            }
        }
        closeSocket();
        fallback_active_ = true;
    }

    out_dets.clear();
    out_has_dets = false;
    return local_fallback_ ? local_fallback_->estimate(bgr_frame) : cv::Mat{};
}

std::unique_ptr<IDepthEstimator> createRemoteDepthEstimator() {
    return std::make_unique<RemoteDepthEstimator>();
}

} // namespace robot_vision
