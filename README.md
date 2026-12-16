# Robot Vision Prototype (v0.1.0)

Plataforma educativa para un ramo universitario de robótica orientada a visión artificial en robots móviles a bajo costo (*retrofit*).

## Problema y Solución
Los modelos monoculares de profundidad (como **Depth Anything V2**) entregan profundidad *relativa* sin escala métrica y sufren deriva al cambiar de escena. En lugar de instrumentar el entorno con marcadores, este sistema fija **un marcador ArUco de tamaño conocido en el propio chasis del robot**. Cuando la confiabilidad de la escala cae, el robot gira su cámara hacia el chasis, detecta el ArUco, recalibra su escala métrica mediante `solvePnP` (`SOLVEPNP_IPPE_SQUARE`) y retoma la navegación.

## Arquitectura Agnóstica al Hardware
El núcleo de visión (`core/`) está escrito en **C++17 puro** (OpenCV + ONNX Runtime), sin ninguna dependencia de Android (`<jni.h>`, `<android/log.h>`). La v0.1 se ejecuta en un **Samsung Galaxy S25 FE** (`arm64-v8a`) mediante un adaptador delgado en `platforms/android/`, permitiendo portar el mismo núcleo a Raspberry Pi (Linux ARM) o PC en futuras versiones.

## Estructura del Repositorio
- `core/`: Librería C++17 agnóstica al hardware (`robot_vision_core`).
- `platforms/android/`: App Kotlin (CameraX + HUD) y puente JNI delgado.
- `config/`: Perfiles externos (`camera_intrinsics.json`, `pipeline_config.json`).
- `scripts/`: Exportación de modelos ONNX, generador de ArUco y compilación en Windows.
- `docs/`: Arquitectura, protocolo de validación, licencias y hoja de ruta.

## Inicio Rápido en Windows (PowerShell)
1. Seguir [scripts/README.md](scripts/README.md) para crear el entorno Python, exportar `yolo_person.onnx` y `depth_anything_v2_vits_fp16.onnx`, y generar el marcador ArUco.
2. Configurar OpenCV Android SDK y Android NDK según [platforms/android/README.md](platforms/android/README.md).
3. Ejecutar `.\scripts\build_apk.ps1` para validar dependencias, compilar y copiar el APK a `dist/robot-vision-prototype.apk`.
