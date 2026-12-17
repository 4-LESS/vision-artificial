# Scripts de Preparación y Compilación (Windows PowerShell)

## 1. Entorno Python y Modelos ONNX
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r scripts\requirements.txt

python scripts\export_yolo.py
python scripts\export_depth.py --size 224 --quantize both
python scripts\generate_aruco.py --id 0
```

## 2. Subir Modelos para Hot-Swap (sin recompilar APK)
```powershell
.\scripts\push_models.ps1
```
Luego presiona **Refrescar** en el HUD de la app.

## 2. Compilar APK
Asegúrate de tener definidas las variables de entorno `ANDROID_HOME` y `OPENCV_ANDROID_SDK`:
```powershell
.\scripts\build_apk.ps1
```
El binario final quedará en `dist\robot-vision-prototype.apk`.
