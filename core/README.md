# Core (`robot_vision_core`)

Librería C++17 agnóstica al hardware (0% dependencias de Android).

## Dependencias
- Compilador C++17
- OpenCV >= 4.5 (`core`, `imgproc`, `calib3d`, `objdetect` / `aruco`)
- ONNX Runtime C++ API

## Características v0.1.2
- `Ort::Env` único compartido (`ort_env_singleton.hpp`), `allow_spinning=0`, inicializadores fuera de arena y registro explícito de **XNNPACK EP** (`2` hilos YOLO + `4` hilos Depth).
- Hilo asíncrono dedicado (`AsyncDepthWorker`) con política *keep-only-latest*, *double-buffering* y *hot-swap* `drain-then-load`.
- Sincronización por `frame_id` entre el mapa de profundidad asíncrono y las detecciones ArUco antes de recalibrar el factor de escala `s`.
- Muestreo de profundidad y generación condicional de `COLORMAP_INFERNO` en resolución nativa (`168×224` 4:3 o cuadrado) sin doble reescalado.

## Características v0.1.1
- Lectura dinámica de forma de salida ONNX (`GetShape()`) en `DepthAnythingOnnx` para soportar múltiplos de 14 (`196`, `224`, `252`).
- Intercambio de modelos en caliente (*hot-swap*) thread-safe mediante `VisionPipeline::reloadDepthModel(const DepthModelConfig&)` con reinicio automático de `ICalibrator::reset()`.

## Compilación en Linux / Raspberry Pi
```bash
mkdir build && cd build
cmake .. -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build . -j$(nproc)
```

## Compilación en Android NDK
Se enlaza automáticamente desde `platforms/android/app/src/main/cpp/CMakeLists.txt` mediante `add_subdirectory`.
