"""Ventana PySide6 minimalista para offloading conjunto YOLO+Depth con hot-swap."""

from pathlib import Path
import socket
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QVBoxLayout, QWidget,
)
from gpu_engine import GpuDepthEngine
from tcp_server import RvdpTcpServer
from yolo_gpu import YoloGpuEngine


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class MainWindow(QMainWindow):
    frame_received = Signal(object, float, float, int, str)

    def __init__(self, models_dir: Path) -> None:
        super().__init__()
        self.setWindowTitle("Robot Vision - GPU Offload Server (RVDP v1.1)")
        self.resize(840, 600)
        self.models_dir = models_dir
        self.server: RvdpTcpServer | None = None
        self.gpu_tag = "--"

        self.depth_combo = QComboBox()
        self.yolo_combo = QComboBox()
        self._scan_models()
        self.depth_combo.currentIndexChanged.connect(self._on_depth_changed)
        self.yolo_combo.currentIndexChanged.connect(self._on_yolo_changed)

        self.port_input = QLineEdit("5005")
        self.port_input.setFixedWidth(56)
        self.toggle_btn = QPushButton("Iniciar")
        self.toggle_btn.clicked.connect(self._toggle_server)
        self.ip_label = QLabel(f"IP: {get_local_ip()}")

        top = QHBoxLayout()
        top.addWidget(QLabel("Depth:"))
        top.addWidget(self.depth_combo, 1)
        top.addWidget(QLabel("YOLO:"))
        top.addWidget(self.yolo_combo, 1)
        top.addWidget(QLabel("Puerto:"))
        top.addWidget(self.port_input)
        top.addWidget(self.toggle_btn)
        top.addWidget(self.ip_label)

        self.preview = QLabel("Esperando frames...")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background-color: #111; color: #aaa;")
        self.status_label = QLabel("GPU: -- | Depth+YOLO: -- ms | RX FPS: -- | Personas: 0")

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status_label)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.frame_received.connect(self._update_ui)

    def _scan_models(self) -> None:
        self.depth_combo.clear()
        self.yolo_combo.clear()
        if not self.models_dir.exists():
            return
        for p in sorted(self.models_dir.glob("*.onnx")):
            if "yolo" in p.name.lower():
                self.yolo_combo.addItem(p.name, str(p))
            else:
                self.depth_combo.addItem(p.name, str(p))

    def _toggle_server(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
            self.toggle_btn.setText("Iniciar")
            self.status_label.setText("GPU: Detenido | RX FPS: 0 | Personas: 0")
            return

        depth_path = self.depth_combo.currentData()
        if not depth_path:
            self.status_label.setText("Error: no hay modelos Depth .onnx en dist/models/")
            return
        yolo_path = self.yolo_combo.currentData()
        port = int(self.port_input.text() or "5005")

        depth_eng = GpuDepthEngine(depth_path)
        yolo_eng = YoloGpuEngine(yolo_path) if yolo_path else None
        self.gpu_tag = "CUDA" if "CUDA" in depth_eng.active_provider else "CPU"
        self.server = RvdpTcpServer(
            depth_eng, yolo_eng, port=port,
            on_frame=lambda vis, fps, ms, n, ip: self.frame_received.emit(vis, fps, ms, n, ip),
        )
        self.server.start()
        self.toggle_btn.setText("Detener")
        self.status_label.setText(f"GPU: {self.gpu_tag} | Escuchando :{port} | Esperando cliente...")

    def _on_depth_changed(self) -> None:
        path = self.depth_combo.currentData()
        if self.server is not None and path:
            prov = self.server.reload_depth(path)
            self.gpu_tag = "CUDA" if "CUDA" in prov else "CPU"

    def _on_yolo_changed(self) -> None:
        path = self.yolo_combo.currentData()
        if self.server is not None and path:
            self.server.reload_yolo(path)

    @Slot(object, float, float, int, str)
    def _update_ui(self, bgr: np.ndarray, fps: float, infer_ms: float, num_persons: int, _ip: str) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.preview.setPixmap(
            QPixmap.fromImage(qimg).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.status_label.setText(
            f"GPU: {self.gpu_tag} | Depth+YOLO: {infer_ms:.1f} ms | RX FPS: {fps:.1f} | Personas: {num_persons}"
        )

    def closeEvent(self, event) -> None:
        if self.server is not None:
            self.server.stop()
        super().closeEvent(event)
