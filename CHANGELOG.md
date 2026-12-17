# Changelog

## [0.1.3.1] - 2026-12-17
### Correcciones y Optimización
- Contenedor con relación de aspecto fija `4:3` (`FIT_CENTER`) envolviendo `PreviewView` y `OverlayView` en Android para eliminar el estiramiento de pantalla y garantizar alineación 1:1 de cajas y marcadores ArUco.
- Separación de métricas en `core/` y HUD entre FPS del lazo local (`Cam/ArUco`), FPS efectivo de inferencia (`AI FPS` medido por `frame_id` nuevo), `RTT`, `GPU ms` y `Age ms`.

### Alcance Incluido
- Actualización del protocolo binario a `RVDP v1.1` (`RVR2`) transportando detecciones YOLO + mapa de profundidad `uint16` en un solo paquete sincronizado por `frame_id`.
- Inferencia conjunta `YOLO + Depth` en `platforms/windows/` con soporte para `Depth Anything V2 Base/Small` (`308x420` / `392x518`), `YOLO11s 640` y cambio de modelos en caliente desde la UI de Windows.
- Manifiesto móvil simplificado (`remote_usb`, `remote_wifi`, `local_cpu_fallback`) y modo ArUco-only en Android con *fallback* automático completo a CPU local.

## [0.1.3] - 2026-12-16
### Alcance Incluido
- Protocolo TCP binario ligero (`RVDP v1`) con `TCP_NODELAY`, `frame_id`, compresión JPEG en subida y empaquetado `uint16` + `(min, max)` en bajada.
- Implementación de `RemoteDepthEstimator` (`IDepthEstimator`) en `core/` usando sockets POSIX con *fallback* automático a inferencia local CPU ante desconexión o timeout.
- Aplicación de escritorio y servidor GPU en `platforms/windows/` (`PySide6` + `onnxruntime-gpu` CUDA) con visualizador en vivo del mapa de profundidad y métricas de latencia/FPS.
- Perfiles `dav2_remote_usb` (`adb reverse`) y `dav2_remote_wifi` en `config/models_manifest.json` con indicador de estado `REMOTE GPU` / `LOCAL FALLBACK` en el HUD de Android.

## [0.1.2] - 2026-12-16
### Correcciones y Optimización
- Habilitación de compilación nativa `-O3` en CMake para builds `assembleDebug`.
- Registro explícito de XNNPACK EP con `allow_spinning=0`, `Ort::Env` único compartido, inicializadores fuera de arena y partición de hilos `2` (YOLO) + `4` (Depth) para los núcleos de rendimiento ARM64.
- Preasignación de tensores y nombres de entrada/salida en `init()` para `YoloOnnxDetector` y `DepthAnythingOnnx`.
- Eliminación del bucle `YUV -> NV21` en Kotlin mediante paso directo de planos YUV (`ByteBuffer` + strides) a `jni_bridge.cpp`, reutilizando el plano Y en `ArucoCalibrator` con cálculo de luminancia en `160x120`.
- Muestreo de profundidad en resolución nativa del modelo (sin doble reescalado `224x224 -> 640x480 -> 256x256`) y generación condicional de `COLORMAP_INFERNO` solo cuando el preview está activo.
- Fallback automático a `filesDir` en `ModelRegistry.kt` ante fallos de `getExternalFilesDir` en Android 16.

### Alcance Incluido
- Soporte de exportación 4:3 (`168x224`, múltiplo exacto de 14) en `scripts/export_depth.py` y perfiles XNNPACK FP32/INT8 en `config/models_manifest.json`.
- Desacoplamiento de `IDepthEstimator` en un hilo asíncrono dedicado (`AsyncDepthWorker` en `core/`) con política *keep-only-latest*, *double-buffering*, *hot-swap* `drain-then-load` y control de antigüedad (`depth_age_ms`).
- Sincronización por `frame_id` entre el mapa de profundidad asíncrono y las detecciones ArUco para evitar deriva de escala por desfase temporal (*staleness*).

## [0.1.1] - 2026-12-16
### Correcciones y Optimización
- Lectura dinámica de dimensiones de salida ONNX mediante `GetShape()` en `core/` (corrige el desfase diagonal por truncamiento `256x256 -> 252x252` de DINOv2 `patch_size=14`).
- Exportación de `Depth Anything V2 Small` en múltiplos exactos de 14 (`196x196`, `224x224`, `252x252`) en FP32 y cuantización INT8 dinámica selectiva (excluyendo `LayerNormalization`, `Softmax` y salida DPT).
- Optimización de `Ort::SessionOptions` para CPU ARM64 (`intra_op_num_threads` configurable en 4–6 hilos, desactivación de NNAPI por defecto para grafos ViT).

### Alcance Incluido
- Sistema de intercambio de modelos en caliente (*hot-swap*) thread-safe en `core/` con liberación previa de memoria y reinicio automático del calibrador ArUco (`ICalibrator::reset()`).
- Carga externa de modelos y perfiles vía `config/models_manifest.json` en `getExternalFilesDir("models")` con script `scripts/push_models.ps1` para evaluar modelos por `adb push` sin recompilar el APK.
- Selector de modelo activo, botón de refresco y desglose de latencia de profundidad en el HUD de Android.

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
