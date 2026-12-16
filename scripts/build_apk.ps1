$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AndroidDir = Join-Path $RepoRoot "platforms\android"
$AssetsDir = Join-Path $AndroidDir "app\src\main\assets"
$ModelsDir = Join-Path $AssetsDir "models"
$AssetsConfigDir = Join-Path $AssetsDir "config"
$ConfigDir = Join-Path $RepoRoot "config"
$DistDir = Join-Path $RepoRoot "dist"

Write-Host "[1/5] Validando modelos ONNX..." -ForegroundColor Cyan
$YoloModel = Join-Path $ModelsDir "yolo_person.onnx"
$DepthModel = Join-Path $ModelsDir "depth_anything_v2_vits_fp16.onnx"
if (-not (Test-Path $YoloModel)) { throw "Falta $YoloModel. Ejecuta scripts/export_yolo.py" }
if (-not (Test-Path $DepthModel)) { throw "Falta $DepthModel. Ejecuta scripts/export_depth.py" }

Write-Host "[2/5] Validando Android SDK / NDK / OpenCV..." -ForegroundColor Cyan
if (-not $env:ANDROID_HOME -and -not $env:ANDROID_SDK_ROOT) {
    throw "Define ANDROID_HOME o ANDROID_SDK_ROOT apuntando al Android SDK."
}
if (-not $env:OPENCV_ANDROID_SDK) {
    throw "Define OPENCV_ANDROID_SDK apuntando a OpenCV-android-sdk/sdk."
}

Write-Host "[3/5] Copiando config/*.json a assets/config/..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $AssetsConfigDir | Out-Null
Copy-Item -Path (Join-Path $ConfigDir "*.json") -Destination $AssetsConfigDir -Force

Write-Host "[4/5] Compilando APK Release/Debug con Gradle..." -ForegroundColor Cyan
Push-Location $AndroidDir
try {
    if (Test-Path ".\gradlew.bat") {
        .\gradlew.bat assembleDebug
    } else {
        gradle assembleDebug
    }
    if ($LASTEXITCODE -ne 0) { throw "Fallo la compilacion Gradle." }
} finally {
    Pop-Location
}

Write-Host "[5/5] Copiando APK a dist/..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
$BuiltApk = Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"
$TargetApk = Join-Path $DistDir "robot-vision-prototype.apk"
Copy-Item -Path $BuiltApk -Destination $TargetApk -Force
Write-Host "[OK] APK listo en: $TargetApk" -ForegroundColor Green
