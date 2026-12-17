"""Ventana PySide6 minimalista para el servidor de profundidad GPU."""

from pathlib import Path
import socket
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from gpu_engine import GpuDepthEngine
from tcp_server import RvdpTcpServer


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class MainWindow(QMainWindow):
    frame_received = Signal(object, float, float, str)

    def __init__(self, models_dir: Path) -> None:
        super().__init__()
        self.setWindowTitle("Robot Vision - GPU Depth Server (RVDP v1)")
        self.resize(760, 560)
        self.models_dir = models_dir
        self.server: RvdpTcpServer | None = None

        self.model_combo = QComboBox()
        self._scan_models()
        self.port_input = QLineEdit("5005")
        self.port_input.setFixedWidth(64)
        self.toggle_btn = QPushButton("Iniciar")
        self.toggle_btn.clicked.connect(self._toggle_server)
        self.ip_label = QLabel(f"IP: {get_local_ip()} | adb reverse tcp:5005 tcp:5005")

        top = QHBoxLayout()
        top.addWidget(QLabel("Modelo:"))
        top.addWidget(self.model_combo, 1)
        top.addWidget(QLabel("Puerto:"))
        top.addWidget(self.port_input)
        top.addWidget(self.toggle_btn)
        top.addWidget(self.ip_label)

        self.preview = QLabel("Esperando frames...")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background-color: #111; color: #aaa;")

        self.status_label = QLabel("GPU: -- | Infer: -- ms | FPS: -- | Cliente: Esperando")

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status_label)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.frame_received.connect(self._update_ui)

    def _scan_models(self) -> None:
        self.model_combo.clear()
        if self.models_dir.exists():
            for p in sorted(self.models_dir.glob("*.onnx")):
                self.model_combo.addItem(p.name, str(p))

    def _toggle_server(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
            self.toggle_btn.setText("Iniciar")
            self.status_label.setText("GPU: Detenido | Cliente: Desconectado")
            return

        model_path = self.model_combo.currentData()
        if not model_path:
            self.status_label.setText("Error: no hay modelos .onnx en dist/models/")
            return
        port = int(self.port_input.text() or "5005")
        engine = GpuDepthEngine(model_path)
        self.gpu_tag = "CUDA" if "CUDA" in engine.active_provider else "CPU"
        self.server = RvdpTcpServer(
            engine,
            port=port,
            on_frame=lambda vis, fps, ms, ip: self.frame_received.emit(vis, fps, ms, ip),
        )
        self.server.start()
        self.toggle_btn.setText("Detener")
        self.status_label.setText(f"GPU: {self.gpu_tag} | Escuchando :{port} | Cliente: Esperando")

    @Slot(object, float, float, str)
    def _update_ui(self, bgr: np.ndarray, fps: float, infer_ms: float, client_ip: str) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview.setPixmap(pix)
        self.status_label.setText(
            f"GPU: {self.gpu_tag} | Infer: {infer_ms:.1f} ms | FPS: {fps:.1f} | Cliente: {client_ip}"
        )

    def closeEvent(self, event) -> None:
        if self.server is not None:
            self.server.stop()
        super().closeEvent(event)
