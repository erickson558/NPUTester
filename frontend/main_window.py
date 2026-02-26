from __future__ import annotations

import logging
import queue
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from backend.config import EngineEvent, StressConfig, StressMetrics
from backend.hardware_probe import detect_windows_npu_devices, has_amd_npu
from backend.npu_engine import NPUStressEngine


class NPUTesterApp(tk.Tk):
    def __init__(self, logger: logging.Logger, base_dir: Path) -> None:
        super().__init__()
        self.title("NPU Tester")
        self.geometry("760x560")
        self.minsize(720, 500)

        icon_path = base_dir / "npu.ico"
        if icon_path.exists():
            try:
                self.iconbitmap(default=str(icon_path))
            except tk.TclError:
                logger.warning("No se pudo aplicar el icono de ventana.")

        self._logger = logger
        self._engine = NPUStressEngine(logger)
        self._queue: queue.Queue[tuple[str, StressMetrics | EngineEvent]] = queue.Queue()

        self.device_var = tk.StringVar(value="NPU")
        self.openvino_var = tk.BooleanVar(value=True)
        self.batch_var = tk.StringVar(value="8")
        self.feature_var = tk.StringVar(value="1024")
        self.layers_var = tk.StringVar(value="8")
        self.duration_var = tk.StringVar(value="0")

        self.status_var = tk.StringVar(value="Listo")
        self.iterations_var = tk.StringVar(value="0")
        self.throughput_var = tk.StringVar(value="0.00 ops/s")
        self.latency_var = tk.StringVar(value="0.00 ms")
        self.elapsed_var = tk.StringVar(value="0.00 s")
        self.detected_devices_var = tk.StringVar(value="Detectando...")

        self._available_devices = self._detect_openvino_devices()
        self._system_npu_devices = detect_windows_npu_devices()
        self._has_amd_npu = has_amd_npu(self._system_npu_devices)
        self._device_options = self._resolve_device_options()
        if "NPU" not in self._device_options:
            self.device_var.set("CPU")
        if not self._available_devices:
            self.openvino_var.set(False)

        self._build_ui()
        self._report_device_status()
        self.after(120, self._process_events)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)

        config_frame = ttk.LabelFrame(root, text="Configuracion", padding=10)
        config_frame.pack(fill="x")

        ttk.Label(config_frame, text="Dispositivo:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.device_combo = ttk.Combobox(
            config_frame,
            textvariable=self.device_var,
            values=self._device_options,
            state="readonly",
            width=12,
        )
        self.device_combo.grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Checkbutton(
            config_frame,
            text="Usar OpenVINO (requerido para NPU)",
            variable=self.openvino_var,
        ).grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Label(config_frame, textvariable=self.detected_devices_var).grid(
            row=0, column=3, sticky="w", padx=4, pady=4
        )

        ttk.Label(config_frame, text="Batch size:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(config_frame, textvariable=self.batch_var, width=14).grid(
            row=1, column=1, sticky="w", padx=4, pady=4
        )

        ttk.Label(config_frame, text="Feature size:").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(config_frame, textvariable=self.feature_var, width=14).grid(
            row=1, column=3, sticky="w", padx=4, pady=4
        )

        ttk.Label(config_frame, text="Capas:").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(config_frame, textvariable=self.layers_var, width=14).grid(
            row=2, column=1, sticky="w", padx=4, pady=4
        )

        ttk.Label(config_frame, text="Duracion (s, 0=sin limite):").grid(
            row=2, column=2, sticky="w", padx=4, pady=4
        )
        ttk.Entry(config_frame, textvariable=self.duration_var, width=14).grid(
            row=2, column=3, sticky="w", padx=4, pady=4
        )

        controls = ttk.Frame(root, padding=(0, 10, 0, 10))
        controls.pack(fill="x")

        self.start_btn = ttk.Button(controls, text="Iniciar", command=self._start_test)
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = ttk.Button(controls, text="Detener", command=self._stop_test, state="disabled")
        self.stop_btn.pack(side="left")

        self.exit_btn = ttk.Button(controls, text="Salir", command=self._on_close)
        self.exit_btn.pack(side="right")

        ttk.Label(controls, textvariable=self.status_var).pack(side="left", padx=14)

        metrics_frame = ttk.LabelFrame(root, text="Metricas", padding=10)
        metrics_frame.pack(fill="x")

        self._metric_row(metrics_frame, 0, "Iteraciones", self.iterations_var)
        self._metric_row(metrics_frame, 1, "Throughput", self.throughput_var)
        self._metric_row(metrics_frame, 2, "Latencia promedio", self.latency_var)
        self._metric_row(metrics_frame, 3, "Tiempo transcurrido", self.elapsed_var)

        log_frame = ttk.LabelFrame(root, text="Eventos", padding=10)
        log_frame.pack(fill="both", expand=True, pady=(10, 0))

        self.log_text = tk.Text(log_frame, height=13, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True)

    def _detect_openvino_devices(self) -> list[str] | None:
        try:
            import openvino as ov

            return list(ov.Core().available_devices)
        except Exception as exc:
            self._logger.warning("No se pudieron detectar dispositivos OpenVINO: %s", exc)
            return None

    def _resolve_device_options(self) -> tuple[str, ...]:
        if self._available_devices is None:
            return ("NPU", "CPU")
        if "NPU" in self._available_devices:
            return ("NPU", "CPU")
        return ("CPU",)

    def _report_device_status(self) -> None:
        if self._available_devices is None:
            self.detected_devices_var.set("Dispositivos OpenVINO: no disponible")
            self._append_log(
                "WARN",
                "OpenVINO no esta disponible. Para NPU instala dependencias con requirements.txt.",
            )
            self._log_system_npu_devices()
            return

        label = ", ".join(self._available_devices) if self._available_devices else "ninguno"
        self.detected_devices_var.set(f"Dispositivos OpenVINO: {label}")
        if not self._available_devices:
            self._append_log(
                "WARN",
                "OpenVINO cargo pero no detecto dispositivos. "
                "Si estas usando el EXE, recompila con el build actualizado.",
            )
            self._log_system_npu_devices()
            return
        if "NPU" not in self._available_devices:
            self._append_log(
                "WARN",
                f"No se detecto NPU en OpenVINO. Dispositivos actuales: {label}.",
            )
            if self._has_amd_npu:
                self._append_log(
                    "WARN",
                    "Se detecto NPU AMD en Windows, pero OpenVINO no la expone como NPU utilizable. "
                    "Para AMD usa Ryzen AI Software / VitisAIExecutionProvider.",
                )
        self._log_system_npu_devices()

    def _log_system_npu_devices(self) -> None:
        if not self._system_npu_devices:
            return
        for device in self._system_npu_devices:
            vendor = device.manufacturer or "desconocido"
            self._append_log("INFO", f"NPU del sistema detectada: {device.name} (Fabricante: {vendor})")

    @staticmethod
    def _metric_row(parent: ttk.Frame, row: int, label: str, value_var: tk.StringVar) -> None:
        ttk.Label(parent, text=f"{label}:").grid(row=row, column=0, sticky="w", padx=4, pady=2)
        ttk.Label(parent, textvariable=value_var).grid(row=row, column=1, sticky="w", padx=4, pady=2)

    def _start_test(self) -> None:
        selected_device = self.device_var.get().strip().upper()
        use_openvino = bool(self.openvino_var.get())

        if selected_device == "NPU":
            if not use_openvino:
                self._append_log("ERROR", "NPU requiere OpenVINO activado.")
                self.status_var.set("Configuracion invalida")
                return
            if self._available_devices is not None and "NPU" not in self._available_devices:
                available = ", ".join(self._available_devices) if self._available_devices else "ninguno"
                extra = (
                    " Este equipo tiene NPU AMD; para usarla necesitas Ryzen AI Software (VitisAI)."
                    if self._has_amd_npu
                    else ""
                )
                self._append_log(
                    "ERROR",
                    f"NPU no disponible en este backend (OpenVINO). "
                    f"Dispositivos detectados por OpenVINO: {available}.{extra}",
                )
                self.status_var.set("NPU no disponible")
                return

        if selected_device == "CPU" and use_openvino and not self._available_devices:
            self._append_log(
                "WARN",
                "No hay dispositivos OpenVINO detectados. Se usara modo CPU con NumPy.",
            )
            use_openvino = False

        try:
            config = StressConfig(
                device=selected_device,
                batch_size=int(self.batch_var.get()),
                feature_size=int(self.feature_var.get()),
                layer_count=int(self.layers_var.get()),
                target_seconds=int(self.duration_var.get()),
                use_openvino=use_openvino,
            )
            config.validate()
        except Exception as exc:
            self._append_log("ERROR", f"Configuracion invalida: {exc}")
            self.status_var.set("Configuracion invalida")
            return

        try:
            self._engine.start(config, self._on_metrics, self._on_event)
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.status_var.set("Ejecutando...")
        except Exception as exc:
            self._append_log("ERROR", str(exc))
            self.status_var.set("No se pudo iniciar")

    def _stop_test(self) -> None:
        self._engine.stop()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Detenido")

    def _on_metrics(self, metrics: StressMetrics) -> None:
        self._queue.put(("metrics", metrics))

    def _on_event(self, event: EngineEvent) -> None:
        self._queue.put(("event", event))

    def _process_events(self) -> None:
        while not self._queue.empty():
            event_type, payload = self._queue.get_nowait()
            if event_type == "metrics" and isinstance(payload, StressMetrics):
                self.iterations_var.set(str(payload.iterations))
                self.throughput_var.set(f"{payload.throughput_ops_per_second:,.2f} ops/s")
                self.latency_var.set(f"{payload.average_latency_ms:,.2f} ms")
                self.elapsed_var.set(f"{payload.elapsed_seconds:,.2f} s")
            elif event_type == "event" and isinstance(payload, EngineEvent):
                self._append_log(payload.level, payload.message)
                if payload.level == "ERROR":
                    self.status_var.set("Error")
                    self.start_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                elif payload.message == "Prueba finalizada.":
                    self.status_var.set("Finalizado")
                    self.start_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")

        self.after(120, self._process_events)

    def _append_log(self, level: str, message: str) -> None:
        line = f"[{level}] {message}\n"
        self._logger.info("%s %s", level, message)
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        self._engine.stop()
        self.destroy()
