# Protocolo de Validación en Laboratorio (v0.1)

## Objetivo
Verificar la precisión métrica del sistema de autocalibración con ArUco y estimación de distancia a personas en condiciones controladas.

## Materiales
- Teléfono **Samsung Galaxy S25 FE** con `robot-vision-prototype.apk` instalado.
- Marcador ArUco `DICT_4X4_50` (ID 0) impreso a escala real (`0.10 m × 0.10 m`), generado con `scripts/generate_aruco.py`.
- Cinta métrica o telémetro láser.
- Trípode o soporte para fijar el marcador y el teléfono a distintas alturas.

## Procedimiento de Pruebas
1. **Prueba de Escala Estática (1 m, 2 m, 4 m):**
   - Colocar el marcador ArUco visible en escena a `1.0 m` de la cámara. Verificar que el estado pase a `CALIBRATED` y que $Z_{\text{real}}$ del ArUco coincida con `1.00 m ± 0.05 m`.
   - Ubicar a una persona a `1.0 m`, `2.0 m` y `4.0 m` medidos con cinta métrica. Registrar la lectura $Z_{\text{persona}}$ en el HUD.
2. **Prueba de Diferencia de Altura:**
   - Elevar la cámara `0.5 m` por encima del marcador ArUco (simulando cámara en mástil mirando al chasis).
   - Verificar que `SOLVEPNP_IPPE_SQUARE` entregue la distancia perpendicular $t_z$ sin sesgo por inclinación.
3. **Prueba de Degradación y Recalibración:**
   - Cubrir el ArUco y esperar el timeout configurado en `pipeline_config.json` (`degraded_timeout_ms`, `recalibration_timeout_ms`) o cambiar bruscamente la iluminación.
   - Confirmar transición `CALIBRATED -> DEGRADED -> NEEDS_RECALIBRATION` y retorno a `CALIBRATED` al mostrar nuevamente el ArUco.
