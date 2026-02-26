from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class StressConfig:
    """Runtime configuration for the stress worker."""

    device: str
    batch_size: int
    feature_size: int
    layer_count: int
    target_seconds: int
    log_interval_seconds: float = 1.0
    use_openvino: bool = True

    def validate(self) -> None:
        if self.device not in {"NPU", "CPU"}:
            raise ValueError("`device` debe ser 'NPU' o 'CPU'.")
        if self.batch_size < 1:
            raise ValueError("`batch_size` debe ser >= 1.")
        if self.feature_size < 64:
            raise ValueError("`feature_size` debe ser >= 64.")
        if self.layer_count < 1:
            raise ValueError("`layer_count` debe ser >= 1.")
        if self.target_seconds < 0:
            raise ValueError("`target_seconds` no puede ser negativo.")
        if self.log_interval_seconds <= 0:
            raise ValueError("`log_interval_seconds` debe ser > 0.")
        if self.device == "NPU" and not self.use_openvino:
            raise ValueError("Para NPU debes usar OpenVINO.")


@dataclass(slots=True)
class StressMetrics:
    """Point-in-time metrics emitted by the worker."""

    iterations: int
    elapsed_seconds: float
    average_latency_ms: float
    throughput_ops_per_second: float


@dataclass(slots=True)
class EngineEvent:
    """Status or error events emitted by the worker."""

    level: str
    message: str

