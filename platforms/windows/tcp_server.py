"""Servidor TCP binario RVDP v1 (TCP_NODELAY) para offloading de profundidad."""

import socket
import struct
import threading
import time
from typing import Callable, Optional
import cv2
import numpy as np
from gpu_engine import GpuDepthEngine

REQ_FMT = "<4sQHHI"
REQ_SIZE = struct.calcsize(REQ_FMT)  # 20 bytes
RESP_FMT = "<4sQHHfffI"
RESP_SIZE = struct.calcsize(RESP_FMT)  # 32 bytes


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
        engine: GpuDepthEngine,
        port: int = 5005,
        on_frame: Optional[Callable[[np.ndarray, float, float, str], None]] = None,
    ) -> None:
        self.engine = engine
        self.port = port
        self.on_frame = on_frame
        self._running = False
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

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
                magic, frame_id, _req_w, _req_h, payload_len = struct.unpack(REQ_FMT, hdr)
                if magic != b"RVQ1" or payload_len == 0:
                    break
                payload = recv_exact(conn, payload_len)
                if not payload:
                    break

                arr = np.frombuffer(payload, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue

                depth_f32, infer_ms = self.engine.infer(bgr)
                min_v = float(np.min(depth_f32))
                max_v = float(np.max(depth_f32))
                span = max(max_v - min_v, 1e-6)
                u16 = np.clip((depth_f32 - min_v) / span * 65535.0, 0, 65535).astype(np.uint16)
                body = u16.tobytes()

                out_h, out_w = depth_f32.shape[:2]
                resp_hdr = struct.pack(
                    RESP_FMT, b"RVR1", frame_id, out_w, out_h, min_v, max_v, infer_ms, len(body)
                )
                conn.sendall(resp_hdr + body)

                now = time.perf_counter()
                fps = 1.0 / max(now - last_t, 1e-4)
                last_t = now
                if self.on_frame:
                    norm_u8 = (u16 >> 8).astype(np.uint8)
                    vis = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
                    self.on_frame(vis, fps, infer_ms, client_ip)
        except OSError:
            pass
        finally:
            conn.close()
