from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .config import EngineEvent, StressConfig, StressMetrics
from .hardware_probe import detect_windows_npu_devices, has_amd_npu


class InferenceRunner(Protocol):
    def infer_once(self) -> None: ...


@dataclass(slots=True)
class _RuntimeState:
    iterations: int = 0
    elapsed_seconds: float = 0.0
    total_latency_ms: float = 0.0

    def snapshot(self) -> StressMetrics:
        avg_latency = self.total_latency_ms / self.iterations if self.iterations else 0.0
        throughput = self.iterations / self.elapsed_seconds if self.elapsed_seconds else 0.0
        return StressMetrics(
            iterations=self.iterations,
            elapsed_seconds=self.elapsed_seconds,
            average_latency_ms=avg_latency,
            throughput_ops_per_second=throughput,
        )


class NumpyRunner:
    """CPU fallback runner when OpenVINO is disabled."""

    def __init__(self, config: StressConfig) -> None:
        rng = np.random.default_rng(1234)
        self._weights = [
            rng.standard_normal((config.feature_size, config.feature_size), dtype=np.float32)
            for _ in range(config.layer_count)
        ]
        self._input = rng.standard_normal(
            (config.batch_size, config.feature_size), dtype=np.float32
        )

    def infer_once(self) -> None:
        x = self._input
        for weight in self._weights:
            x = x @ weight
            np.maximum(x, 0.0, out=x)


class OpenVINORunner:
    """OpenVINO runner for NPU or CPU devices."""

    def __init__(self, config: StressConfig) -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeError(
                "OpenVINO no esta instalado. Ejecuta: python -m pip install openvino"
            ) from exc

        self._ov = ov
        self._ops = ov.opset13
        self._config = config
        self._rng = np.random.default_rng(42)
        self._input_data = self._rng.standard_normal(
            (config.batch_size, config.feature_size), dtype=np.float32
        )

        core = ov.Core()
        available_devices = set(core.available_devices)
        if config.device not in available_devices:
            available = ", ".join(sorted(available_devices)) if available_devices else "ninguno"
            extra_hint = ""
            if config.device == "NPU":
                system_npu_devices = detect_windows_npu_devices()
                if has_amd_npu(system_npu_devices):
                    extra_hint = (
                        " Se detecto NPU AMD en Windows; este backend OpenVINO no la expone como NPU. "
                        "Para AMD usa Ryzen AI Software (VitisAIExecutionProvider)."
                    )
            raise RuntimeError(
                f"El dispositivo {config.device} no esta disponible en OpenVINO. "
                f"Dispositivos detectados: {available}.{extra_hint}"
            )

        model = self._build_model()
        compile_options = {"PERFORMANCE_HINT": "THROUGHPUT"}
        self._compiled_model = core.compile_model(model, config.device, compile_options)
        self._infer_request = self._compiled_model.create_infer_request()
        self._input_tensor_name = self._compiled_model.input(0).get_any_name()

    def _build_model(self):  # type: ignore[no-untyped-def]
        input_node = self._ops.parameter(
            [self._config.batch_size, self._config.feature_size],
            self._ov.Type.f32,
            name="input",
        )
        x = input_node
        for idx in range(self._config.layer_count):
            weights = self._rng.standard_normal(
                (self._config.feature_size, self._config.feature_size), dtype=np.float32
            )
            weight_node = self._ops.constant(weights, name=f"w_{idx}")
            x = self._ops.matmul(x, weight_node, False, False)
            x = self._ops.relu(x)

        output = self._ops.result(x, name="output")
        return self._ov.Model([output], [input_node], "npu_stress_model")

    def infer_once(self) -> None:
        self._infer_request.infer({self._input_tensor_name: self._input_data})


class NPUStressEngine:
    """Threaded stress engine so UI stays responsive."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(
        self,
        config: StressConfig,
        on_metrics: Callable[[StressMetrics], None],
        on_event: Callable[[EngineEvent], None],
    ) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Ya hay una prueba en ejecucion.")

            config.validate()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(config, on_metrics, on_event),
                daemon=True,
                name="npu-stress-worker",
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=3.0)

    def _run_worker(
        self,
        config: StressConfig,
        on_metrics: Callable[[StressMetrics], None],
        on_event: Callable[[EngineEvent], None],
    ) -> None:
        self._emit_event(on_event, "INFO", f"Iniciando prueba en {config.device}...")
        self._logger.info("Stress test started on %s", config.device)

        try:
            runner: InferenceRunner = OpenVINORunner(config) if config.use_openvino else NumpyRunner(config)
        except Exception as exc:
            self._logger.exception("Runner init failed")
            self._emit_event(on_event, "ERROR", f"No se pudo iniciar: {exc}")
            return

        state = _RuntimeState()
        start_ts = time.perf_counter()
        next_emit = start_ts + config.log_interval_seconds

        try:
            while not self._stop_event.is_set():
                lap_start = time.perf_counter()
                runner.infer_once()
                lap_end = time.perf_counter()

                state.iterations += 1
                state.elapsed_seconds = lap_end - start_ts
                state.total_latency_ms += (lap_end - lap_start) * 1000.0

                if lap_end >= next_emit:
                    on_metrics(state.snapshot())
                    next_emit = lap_end + config.log_interval_seconds

                if config.target_seconds and state.elapsed_seconds >= config.target_seconds:
                    self._emit_event(
                        on_event,
                        "INFO",
                        f"Duracion objetivo alcanzada ({config.target_seconds}s).",
                    )
                    break

            on_metrics(state.snapshot())
            self._emit_event(on_event, "INFO", "Prueba finalizada.")
            self._logger.info(
                "Stress test ended: iterations=%s elapsed=%.2fs",
                state.iterations,
                state.elapsed_seconds,
            )
        except Exception as exc:
            self._logger.exception("Worker loop failed")
            self._emit_event(on_event, "ERROR", f"Error en ejecucion: {exc}")

    @staticmethod
    def _emit_event(on_event: Callable[[EngineEvent], None], level: str, message: str) -> None:
        on_event(EngineEvent(level=level, message=message))
