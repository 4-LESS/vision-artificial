"""Motor de inferencia de profundidad en GPU (CUDA) con fallback a CPU."""

import gc
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort


class GpuDepthEngine:
    def __init__(self, model_path: str, norm_type: str = "imagenet") -> None:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
        self.model_path = str(Path(model_path))
        self.norm_type = norm_type
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_h = inp.shape[2] if isinstance(inp.shape[2], int) else 168
        self.in_w = inp.shape[3] if isinstance(inp.shape[3], int) else 224
        self.output_name = self.session.get_outputs()[0].name

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def release(self) -> None:
        self.session = None
        gc.collect()

    def infer(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, float]:
        if self.session is None:
            return np.zeros((self.in_h, self.in_w), dtype=np.float32), 0.0
        t0 = time.perf_counter()
        resized = cv2.resize(bgr_frame, (self.in_w, self.in_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.norm_type != "zero_one":
            rgb = (rgb - self._mean) / self._std
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        raw = np.squeeze(outputs[0]).astype(np.float32)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return raw, infer_ms
