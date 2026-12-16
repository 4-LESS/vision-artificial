# Core (`robot_vision_core`)

Librería C++17 agnóstica al hardware (0% dependencias de Android).

## Dependencias
- Compilador C++17
- OpenCV >= 4.5 (`core`, `imgproc`, `calib3d`, `objdetect` / `aruco`)
- ONNX Runtime C++ API

## Compilación en Linux / Raspberry Pi
```bash
mkdir build && cd build
cmake .. -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build . -j$(nproc)
```

## Compilación en Android NDK
Se enlaza automáticamente desde `platforms/android/app/src/main/cpp/CMakeLists.txt` mediante `add_subdirectory`.
