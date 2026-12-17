# Licencias y Ruta de Migración

## Componentes de v0.1
- **Depth Anything V2 Small (`vits`):** Licencia **Apache 2.0** (permisiva, apta para uso académico y comercial).
- **Depth Anything V2 Base (`vitb`):** Licencia **CC-BY-NC-4.0** (uso académico / no comercial en offloading GPU v0.1.3.1).
- **OpenCV:** Licencia **Apache 2.0** (OpenCV >= 4.5).
- **ONNX Runtime:** Licencia **MIT**.
- **YOLO11n (Ultralytics):** Licencia **AGPL-3.0**.

## Implicancia para el Proyecto
La licencia **AGPL-3.0** de Ultralytics exige liberar el código fuente si el software se distribuye o expone en red bajo términos propietarios. Para una plataforma educativa abierta no representa un bloqueo inmediato en v0.1, pero limita la adopción industrial o comercialización futura.

## Ruta de Migración (v0.4)
Gracias a la interfaz pura `IDetector` en `core/include/interfaces/i_detector.hpp`, reemplazar YOLO11n no requiere modificar `VisionPipeline` ni `platforms/android/`:
- **Alternativa 1:** **YOLOX** (Apache 2.0) exportado a ONNX.
- **Alternativa 2:** **RT-DETR** (Apache 2.0) exportado a ONNX.

Basta con implementar un nuevo `IDetector` en `core/src/` y seleccionarlo por configuración.
