# NPU Tester

Aplicacion de escritorio en Python para estresar NPU (o CPU) con una carga sintentica de inferencia.

## Ejecutar desde Python

```powershell
python -m pip install -r requirements.txt
python app.py
```

## Generar EXE (mismo directorio)

```powershell
.\build_exe.ps1
```

El script genera `NPUTester.exe` en esta misma carpeta y usa `npu.ico` como icono.

## Nota importante

- Para usar NPU necesitas drivers compatibles y que OpenVINO detecte `NPU` en `available_devices`.
- Si no aparece `NPU`, prueba primero en modo `CPU` para validar funcionamiento general.

