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

## Evaluación de Modelos en Caliente (Hot-Swap)
1. Exporta variantes en `dist/models/`: `python scripts\export_depth.py --size 224 --quantize both`
2. Súbelas al dispositivo sin recompilar el APK: `.\scripts\push_models.ps1`
3. En la app, presiona **Refrescar** y selecciona el perfil deseado en el menú desplegable inferior izquierdo.
