"""Servidor TCP binario RVDP v1.1 (RVQ1 -> RVR2) con inferencia conjunta YOLO+Depth."""

import socket
import struct
import threading
import time
from typing import Callable, Optional
import cv2
import numpy as np
from gpu_engine import GpuDepthEngine
from yolo_gpu import YoloGpuEngine

REQ_FMT = "<4sQHHI"
REQ_SIZE = struct.calcsize(REQ_FMT)  # 20 bytes
RESP_FMT = "<4sQHHfffHHI"
RESP_SIZE = struct.calcsize(RESP_FMT)  # 36 bytes


def recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class RvdpTcpServer:
    def __init__(
        self,
        depth_engine: GpuDepthEngine,
        yolo_engine: Optional[YoloGpuEngine] = None,
        port: int = 5005,
        on_frame: Optional[Callable[[np.ndarray, float, float, int, str], None]] = None,
    ) -> None:
        self.depth_engine = depth_engine
        self.yolo_engine = yolo_engine
        self.port = port
        self.on_frame = on_frame
        self._engine_lock = threading.Lock()
        self._running = False
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

    def reload_depth(self, model_path: str) -> str:
        with self._engine_lock:
            self.depth_engine.release()
            self.depth_engine = GpuDepthEngine(model_path)
            return self.depth_engine.active_provider

    def reload_yolo(self, model_path: str) -> str:
        with self._engine_lock:
            if self.yolo_engine is not None:
                self.yolo_engine.release()
            self.yolo_engine = YoloGpuEngine(model_path)
            return self.yolo_engine.active_provider

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", self.port))
        self._sock.listen(2)
        self._sock.settimeout(0.5)
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=1.5)
        with self._engine_lock:
            self.depth_engine.release()
            if self.yolo_engine:
                self.yolo_engine.release()

    def _accept_loop(self) -> None:
        while self._running and self._sock:
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn, addr[0]), daemon=True).start()

    def _handle_client(self, conn: socket.socket, client_ip: str) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        last_t = time.perf_counter()
        try:
            while self._running:
                hdr = recv_exact(conn, REQ_SIZE)
                if not hdr:
                    break
                magic, frame_id, _rw, _rh, payload_len = struct.unpack(REQ_FMT, hdr)
                if magic != b"RVQ1" or payload_len == 0:
                    break
                payload = recv_exact(conn, payload_len)
                if not payload:
                    break

                bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue

                with self._engine_lock:
                    dets, yolo_ms = self.yolo_engine.infer(bgr) if self.yolo_engine else ([], 0.0)
                    depth_f32, depth_ms = self.depth_engine.infer(bgr)

                total_ms = yolo_ms + depth_ms
                min_v, max_v = float(np.min(depth_f32)), float(np.max(depth_f32))
                span = max(max_v - min_v, 1e-6)
                u16 = np.clip((depth_f32 - min_v) / span * 65535.0, 0, 65535).astype(np.uint16)

                det_bytes = b"".join(struct.pack("<5f", *d) for d in dets)
                depth_bytes = u16.tobytes()
                out_h, out_w = depth_f32.shape[:2]
                resp_hdr = struct.pack(
                    RESP_FMT, b"RVR2", frame_id, out_w, out_h, min_v, max_v,
                    total_ms, len(dets), 0, len(depth_bytes)
                )
                conn.sendall(resp_hdr + det_bytes + depth_bytes)

                now = time.perf_counter()
                fps = 1.0 / max(now - last_t, 1e-4)
                last_t = now
                if self.on_frame:
                    vis = cv2.applyColorMap((u16 >> 8).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    for x1, y1, x2, y2, conf in dets:
                        cv2.rectangle(vis, (int(x1 * out_w), int(y1 * out_h)), (int(x2 * out_w), int(y2 * out_h)), (0, 255, 255), 2)
                    self.on_frame(vis, fps, total_ms, len(dets), client_ip)
        except OSError:
            pass
        finally:
            conn.close()
