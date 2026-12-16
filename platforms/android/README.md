# Adaptador Android (`platforms/android`)

## Requisitos
1. **Android SDK + NDK** (v26+ recomendado) con variable `ANDROID_HOME` configurada.
2. **OpenCV Android SDK** (4.9+) con variable `OPENCV_ANDROID_SDK` apuntando a `<OpenCV-android-sdk>/sdk`.
3. **Modelos ONNX** generados en `app/src/main/assets/models/` mediante `scripts/export_yolo.py` y `scripts/export_depth.py`.

## Compilación e Instalación por ADB
```powershell
.\scripts\build_apk.ps1
adb install -r dist\robot-vision-prototype.apk
```
