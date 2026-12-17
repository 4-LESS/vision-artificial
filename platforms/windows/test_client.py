"""Cliente CLI de prueba para verificar RTT y reconstruccion RVDP v1.1 (RVR2)."""

import argparse
import socket
import struct
import time
import cv2
import numpy as np

REQ_FMT = "<4sQHHI"
RESP_FMT = "<4sQHHfffHHI"
DET_SIZE = 20


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket cerrado")
        buf.extend(chunk)
    return bytes(buf)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    img = np.zeros((336, 448, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 60), (360, 280), (200, 150, 100), -1)
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    payload = jpg.tobytes()

    with socket.create_connection((args.host, args.port), timeout=2.0) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for fid in range(1, args.count + 1):
            t0 = time.perf_counter()
            sock.sendall(struct.pack(REQ_FMT, b"RVQ1", fid, 448, 336, len(payload)) + payload)
            hdr = recv_exact(sock, struct.calcsize(RESP_FMT))
            magic, rfid, ow, oh, min_v, max_v, srv_ms, ndets, _res, rlen = struct.unpack(RESP_FMT, hdr)
            det_raw = recv_exact(sock, ndets * DET_SIZE) if ndets > 0 else b""
            body = recv_exact(sock, rlen)
            u16 = np.frombuffer(body, dtype=np.uint16).reshape((oh, ow))
            depth = min_v + (u16.astype(np.float32) / 65535.0) * (max_v - min_v)
            rtt = (time.perf_counter() - t0) * 1000.0
            print(f"[{magic.decode()} fid={rfid}] {ow}x{oh} dets={ndets} srv={srv_ms:.1f}ms rtt={rtt:.1f}ms range=[{depth.min():.2f},{depth.max():.2f}]")


if __name__ == "__main__":
    main()
