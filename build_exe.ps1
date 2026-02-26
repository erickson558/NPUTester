param(
    [string]$AppName = "NPUTester",
    [string]$EntryPoint = "app.py",
    [string]$IconPath = "npu.ico"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $EntryPoint)) {
    throw "No se encontro el archivo de entrada: $EntryPoint"
}
if (-not (Test-Path $IconPath)) {
    throw "No se encontro el icono: $IconPath"
}

$entryPointFull = (Resolve-Path $EntryPoint).Path
$iconFull = (Resolve-Path $IconPath).Path

Write-Host "Instalando/actualizando dependencias..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "Detectando runtime de OpenVINO..."
$openvinoLibDir = (python -c "import openvino, pathlib; print(pathlib.Path(openvino.__file__).resolve().parent / 'libs')").Trim()
if (-not (Test-Path $openvinoLibDir)) {
    throw "No se encontro la carpeta de librerias de OpenVINO: $openvinoLibDir"
}
$openvinoDllSpec = "$openvinoLibDir\\*.dll;openvino\\libs"
$openvinoCacheJson = "$openvinoLibDir\\cache.json"

Write-Host "Compilando EXE con PyInstaller..."
$pyinstallerArgs = @(
    "--noconfirm",
    "--onefile",
    "--windowed",
    "--name", $AppName,
    "--icon", $iconFull,
    "--distpath", ".",
    "--workpath", "build",
    "--specpath", ".",
    "--collect-submodules", "openvino",
    "--add-binary", $openvinoDllSpec,
    "--exclude-module", "torch",
    "--exclude-module", "torchvision",
    "--exclude-module", "torchaudio",
    "--exclude-module", "tensorflow",
    "--exclude-module", "onnxruntime",
    "--exclude-module", "jax",
    "--exclude-module", "jaxlib"
)

if (Test-Path $openvinoCacheJson) {
    $pyinstallerArgs += @("--add-data", "$openvinoCacheJson;openvino\\libs")
}

$pyinstallerArgs += $entryPointFull
pyinstaller @pyinstallerArgs

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller termino con codigo $LASTEXITCODE"
}

$exePath = Join-Path (Get-Location) "$AppName.exe"
if (Test-Path $exePath) {
    Write-Host "EXE generado: $exePath"
} else {
    throw "No se genero el EXE."
}
