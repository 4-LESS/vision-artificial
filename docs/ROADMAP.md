# Hoja de Ruta (Roadmap)

- **v0.1 (Actual):** Prueba de concepto visual agnóstica al hardware (`core/` C++17 + adaptador Android en S25 FE). YOLO11n + Depth Anything V2 + 1 ArUco + HUD.
- **v0.2:** Precisión métrica y validación (múltiples ArUco para resolver escala `s` y desplazamiento `t`, calibración intrínseca ChArUco in-app, exportación de logs `.csv`).
- **v0.3:** Estabilidad en terreno real (tracking ligero + filtro de Kalman 1D sobre distancia por persona, ajuste fino de máquina de estados ante cambios de luz/terreno).
- **v0.4:** Licencias y portabilidad (detector intercambiable 100% Apache 2.0 como YOLOX/RT-DETR, perfiles de rendimiento para Android gama baja y adaptador inicial `platforms/linux/` para Raspberry Pi).
- **v0.5:** Integración con el robot (módulo sink USB-Serial / UDP-WiFi enviando `(x_norm, z_metros, estado)` y recibiendo confirmación cuando el robot apunta al chasis).
- **v1.0 (Meta):** Plataforma educativa lista para el ramo cumpliendo:
  1. Error relativo menor al 10% en `0.5–5.0 m`.
  2. Cero recompilación para estudiantes.
  3. Lazo cerrado estable a `>= 15 Hz` con autorrecalibración en chasis.
  4. Validada en más de una plataforma de hardware.
