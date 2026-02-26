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

Write-Host "Compilando EXE con PyInstaller..."
pyinstaller `
    --noconfirm `
    --clean `
    --onefile `
    --windowed `
    --name $AppName `
    --icon $iconFull `
    --distpath . `
    --workpath build `
    --specpath . `
    $entryPointFull

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller termino con codigo $LASTEXITCODE"
}

$exePath = Join-Path (Get-Location) "$AppName.exe"
if (Test-Path $exePath) {
    Write-Host "EXE generado: $exePath"
} else {
    throw "No se genero el EXE."
}
