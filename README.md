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

## Ryzen AI (AMD)

- Si tu equipo es `AMD Ryzen AI` (por ejemplo Hawk Point como Ryzen 5 8645HS), Windows puede detectar la NPU, pero OpenVINO normalmente no la expone como `NPU` utilizable.
- En ese caso la app mostrara aviso de backend no compatible.
- Para usar la NPU de AMD necesitas el stack de AMD Ryzen AI (`VitisAIExecutionProvider`), no solo OpenVINO.
