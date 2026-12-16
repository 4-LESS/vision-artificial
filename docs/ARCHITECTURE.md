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

## Flujo de Datos por Frame
1. **Captura:** `CameraController` recibe `ImageProxy` (`YUV_420_888`) con `STRATEGY_KEEP_ONLY_LATEST`.
2. **Marshaling JNI:** `jni_bridge.cpp` convierte YUV a `cv::Mat` BGR y llama a `VisionPipeline::processFrame()`.
3. **Inferencia y Calibración:**
   - `YoloOnnxDetector` detecta personas (`u_norm, v_norm, w_norm, h_norm, confidence`).
   - `DepthAnythingOnnx` genera el mapa de disparidad relativa $d(u,v)$.
   - `ArucoCalibrator` busca marcadores `DICT_4X4_50`, calcula $Z_{\text{real}} = t_z$ con `SOLVEPNP_IPPE_SQUARE`, muestrea la mediana de $d(u,v)$ en el polígono del ArUco y actualiza el factor de escala $s$ mediante EMA.
   - `VisionPipeline` muestrea la mediana de $d(u,v)$ en el **40% central** de cada persona y calcula $Z_{\text{persona}} = \frac{1}{s \cdot d_{\text{persona}}}$.
4. **Salida:** `FrameTelemetry` retorna al puente JNI y se renderiza en `OverlayView` y `HudController`.
