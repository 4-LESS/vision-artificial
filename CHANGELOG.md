# Changelog

## [0.1.0] - 2026-12-16
### Alcance Incluido
- Núcleo C++17 agnóstico al hardware (`core/`) con interfaces `IDetector`, `IDepthEstimator` e `ICalibrator`.
- Detección de personas con `YOLO11n` (ONNX `320x320`, clase `0`, NMS) sobre ONNX Runtime (NNAPI con fallback a CPU/XNNPACK).
- Estimación de profundidad relativa con `Depth Anything V2 Small` (ONNX FP16 `256x256`).
- Autocalibración métrica con 1 marcador ArUco `DICT_4X4_50` usando `cv::solvePnP` (`SOLVEPNP_IPPE_SQUARE`), filtro EMA sobre escala `s` y máquina de estados (`CALIBRATED`, `DEGRADED`, `NEEDS_RECALIBRATION`).
- Estimación de distancia por persona muestreando la mediana del 40% central de la bounding box.
- App Android (`platforms/android/`) con CameraX (`STRATEGY_KEEP_ONLY_LATEST`), puente JNI y HUD mínimo (cajas en metros, ArUco, estado, FPS/latencia y toggle de mapa de profundidad).
- Configuración externa en `config/camera_intrinsics.json` y `config/pipeline_config.json`.

### Exclusiones Explícitas (Fuera de Alcance en v0.1)
- Envío de coordenadas o telemetría al robot (USB-Serial / UDP-WiFi, planificado para v0.5).
- Calibración intrínseca ChArUco in-app y exportación de logs `.csv` (planificado para v0.2).
- Tracking multi-frame / filtro de Kalman 1D (planificado para v0.3).
- Adaptador `platforms/linux/` para Raspberry Pi (planificado para v0.4).
