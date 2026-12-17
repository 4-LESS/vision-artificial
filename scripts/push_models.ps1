$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $RepoRoot "dist\models"
$Manifest = Join-Path $RepoRoot "config\models_manifest.json"
$RemoteDir = "/sdcard/Android/data/com.robotvision/files/models"

$Adb = "adb"
if ($env:ANDROID_HOME -and (Test-Path "$env:ANDROID_HOME\platform-tools\adb.exe")) {
    $Adb = "$env:ANDROID_HOME\platform-tools\adb.exe"
}

if (-not (Test-Path $ModelsDir)) { throw "No existe $ModelsDir. Ejecuta scripts/export_depth.py primero." }
if (-not (Test-Path $Manifest)) { throw "No existe $Manifest." }

Write-Host "[1/3] Creando directorio remoto en el dispositivo..." -ForegroundColor Cyan
& $Adb shell "mkdir -p $RemoteDir"

Write-Host "[2/3] Subiendo models_manifest.json..." -ForegroundColor Cyan
& $Adb push $Manifest "$RemoteDir/models_manifest.json"

Write-Host "[3/3] Subiendo modelos .onnx..." -ForegroundColor Cyan
Get-ChildItem -Path $ModelsDir -Filter "*.onnx" | ForEach-Object {
    Write-Host "  -> $($_.Name)"
    & $Adb push $_.FullName "$RemoteDir/$($_.Name)"
}

Write-Host "[OK] Modelos y manifiesto subidos a $RemoteDir" -ForegroundColor Green
