# Arquitectura del Sistema

## Principio de Diseño: `core/` vs `platforms/`
El núcleo (`core/`) es una librería C++17 pura sin conocimiento del sistema operativo ni de la cámara física. Toda la interacción con hardware (CameraX, permisos, UI, JNI) vive en `platforms/android/`.

```text
+-------------------------------------------------------------------+
|                   platforms/android/ (Kotlin + JNI)               |
|  CameraX (YUV_420_888) --> jni_bridge.cpp (YUV->BGR cv::Mat)      |
|                                   |                               |
|                                   v                               |
|  HUD (OverlayView) <-- VisionResult <-- FrameTelemetry            |
+-----------------------------------|-------------------------------+
                                    | (C++17 API pura)
                                    v
+-------------------------------------------------------------------+
|                     core/ (robot_vision_core)                     |
|  VisionPipeline::processFrame(cv::Mat bgr, int64_t timestamp_ms)  |
|    ├── IDetector       (YoloOnnxDetector: 320x320, clase 0, NMS)  |
|    ├── IDepthEstimator (DepthAnythingOnnx: 256x256 FP16)          |
|    └── ICalibrator     (ArucoCalibrator: IPPE_SQUARE + EMA)       |
+-------------------------------------------------------------------+
```

## Flujo de Datos por Frame (v0.1.2 Asíncrono)
1. **Captura Cero-Copia:** `CameraController` entrega `ImageProxy` (`YUV_420_888`) con `STRATEGY_KEEP_ONLY_LATEST` pasando los `ByteBuffer` directos (`Y, U, V`) a `jni_bridge.cpp`.
2. **Lazo Principal (Alta Frecuencia):**
   - `YoloOnnxDetector` detecta personas (`u_norm, v_norm, w_norm, h_norm, confidence`).
   - `ArucoCalibrator::detectOnly` detecta marcadores `DICT_4X4_50` sobre el plano `Y` (gris) y calcula $Z_{\text{real}} = t_z$ con `SOLVEPNP_IPPE_SQUARE`.
   - `VisionPipeline` envía el frame de forma no bloqueante a `AsyncDepthWorker` (*keep-only-latest*).
3. **Hilo Asíncrono de Profundidad (`AsyncDepthWorker`):**
   - `DepthAnythingOnnx` infiere disparidad $d(u,v)$ en su resolución nativa (`168×224` 4:3 o `224×224`) sobre **XNNPACK EP** (`4` hilos, `allow_spinning=0`, `Ort::Env` compartido, partición `2+4` con YOLO).
   - `VisionPipeline` sincroniza por `frame_id` (`|depth.frame_id - aruco.frame_id| <= 1`) antes de actualizar `scale_factor` en `ICalibrator::calibrateFromDepth()`, evitando deriva de escala por desfase temporal (*staleness*) durante giros.
   - Las distancias de personas ($Z_{\text{persona}} = \frac{1}{s \cdot d_{\text{torso}}}$) se muestrean directamente sobre la resolución nativa del último mapa de profundidad disponible.
4. **Salida:** `FrameTelemetry` retorna al puente JNI y se renderiza en `OverlayView` y `HudController`.

## Offloading GPU por TCP (`RVDP v1.1`, v0.1.3.1)
- `RemoteDepthEstimator` (`core/`, sockets POSIX con `TCP_NODELAY`) envía el frame `448×336` en JPEG (`RVQ1`: header 20 B + payload) hacia `platforms/windows/` (`PySide6` + `onnxruntime-gpu` CUDA).
- El servidor ejecuta **YOLO11 + Depth Anything V2 (Small/Base)** en GPU con *hot-swap* en caliente y responde `RVR2` (header 36 B + `num_detections * 20 B` + mapa `uint16[out_w * out_h]`), reconstruido en `core/` a `CV_32FC1`.
- En modo remoto (`remote_detection = true`), Android omite `YOLO` local (modo Solo-ArUco + fusión métrica), y ante desconexión o timeout (`200–250 ms`) activa **fallback automático** a `YOLO + Depth` local en CPU.
- **Contenedor 4:3 y Métricas:** `PreviewView` (`FIT_CENTER`) y `OverlayView` viven dentro de un contenedor 4:3 exacto; el HUD separa `Cam FPS`, `AI FPS` (por `frame_id` nuevo), `RTT`, `GPU ms` y `Age ms`.
