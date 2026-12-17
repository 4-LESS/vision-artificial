# Servidor GPU Windows (`platforms/windows`)

Servidor de offloading de profundidad (`RVDP v1` sobre TCP) con visualizador en vivo (`PySide6` + `onnxruntime-gpu`).

## Instalación en PowerShell
```powershell
python -m venv .venv_win
.\.venv_win\Scripts\Activate.ps1
pip install -r platforms\windows\requirements.txt
```

## Ejecución
1. Asegúrate de tener modelos `.onnx` en `dist/models/` (ver `scripts/export_depth.py`).
2. Inicia el servidor visual:
   ```powershell
   python platforms\windows\app.py
   ```
3. Si conectas el teléfono por USB, ejecuta en otra terminal:
   ```powershell
   adb reverse tcp:5005 tcp:5005
   ```
4. Prueba rápida sin teléfono:
   ```powershell
   python platforms\windows\test_client.py --host 127.0.0.1 --port 5005
   ```
