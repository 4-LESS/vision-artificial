"""Motor YOLO11 en GPU (CUDA) con letterbox, NMS clase 0 y liberacion explicita."""

import gc
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort


class YoloGpuEngine:
    def __init__(self, model_path: str, conf_thresh: float = 0.45, nms_thresh: float = 0.45) -> None:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
        self.model_path = str(Path(model_path))
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.session: ort.InferenceSession | None = ort.InferenceSession(
            self.model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.active_provider = self.session.get_providers()[0]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_h = inp.shape[2] if isinstance(inp.shape[2], int) else 320
        self.in_w = inp.shape[3] if isinstance(inp.shape[3], int) else 320
        self.output_name = self.session.get_outputs()[0].name

    def release(self) -> None:
        self.session = None
        gc.collect()

    def infer(self, bgr_frame: np.ndarray) -> tuple[list[tuple[float, float, float, float, float]], float]:
        if self.session is None:
            return [], 0.0
        t0 = time.perf_counter()
        orig_h, orig_w = bgr_frame.shape[:2]
        scale = min(self.in_w / orig_w, self.in_h / orig_h)
        nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
        pad_x = (self.in_w - nw) / 2.0
        pad_y = (self.in_h - nh) / 2.0

        resized = cv2.resize(bgr_frame, (nw, nh))
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        px, py = int(round(pad_x)), int(round(pad_y))
        canvas[py : py + nh, px : px + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

        out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        preds = np.squeeze(out)  # (84, N)
        scores = preds[4]
        mask = scores >= self.conf_thresh
        if not np.any(mask):
            return [], (time.perf_counter() - t0) * 1000.0

        cx, cy, w, h = preds[0][mask], preds[1][mask], preds[2][mask], preds[3][mask]
        confs = scores[mask]
        boxes_xywh = np.stack([cx - w * 0.5, cy - h * 0.5, w, h], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), self.conf_thresh, self.nms_thresh)

        dets: list[tuple[float, float, float, float, float]] = []
        for idx in np.array(indices).flatten():
            bx, by, bw, bh = boxes_xywh[idx]
            x1 = float(np.clip((bx - pad_x) / (scale * orig_w), 0.0, 1.0))
            y1 = float(np.clip((by - pad_y) / (scale * orig_h), 0.0, 1.0))
            x2 = float(np.clip((bx + bw - pad_x) / (scale * orig_w), 0.0, 1.0))
            y2 = float(np.clip((by + bh - pad_y) / (scale * orig_h), 0.0, 1.0))
            dets.append((x1, y1, x2, y2, float(confs[idx])))

        return dets, (time.perf_counter() - t0) * 1000.0
